"""Robot-independent MANO-to-object temporal contact-region preprocessing."""

from pathlib import Path
import json

import numpy as np
import trimesh
import yaml
from scipy.spatial import cKDTree

from .dexycb import YCB, _table_frame, sequences
from .mano import _ModelUnpickler, _array, decode
from .contact_intent import CONTACT_DISTANCE, INTENT_VERSION, intersect_contact_regions


REGION_VERSION = 6
CONTACT_RADIUS = 0.025
HOI_CONTACT_DISTANCE = CONTACT_DISTANCE


def _finger_masks(model_path):
    with Path(model_path).open("rb") as stream:
        model = _ModelUnpickler(stream, encoding="latin1").load()
    dominant = _array(model["weights"]).argmax(-1)
    return [
        (dominant >= 13) & (dominant <= 15),
        (dominant >= 1) & (dominant <= 3),
        (dominant >= 4) & (dominant <= 6),
        (dominant >= 10) & (dominant <= 12),
        (dominant >= 7) & (dominant <= 9),
    ]


def _longest_valid(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    if not len(starts):
        raise ValueError("no overlapping valid MANO/object-pose interval")
    index = int(np.argmax(ends - starts))
    if ends[index] - starts[index] < 10:
        raise ValueError("valid MANO/object interval shorter than ten source frames")
    return int(starts[index]), int(ends[index])


def _mano_object_track(root, name, mano_model):
    root = Path(root)
    sequence_dir = root / name
    meta = yaml.safe_load((sequence_dir / "meta.yml").read_text())
    if meta["mano_sides"] != ["right"]:
        raise ValueError("the current MANO region decoder requires right-hand sequences")
    with np.load(sequence_dir / "pose.npz") as data:
        object_pose = np.asarray(data["pose_y"][:, meta["ycb_grasp_ind"]], dtype=np.float64)
        mano_pose = np.asarray(data["pose_m"][:, 0], dtype=np.float32)
    valid_object = np.isfinite(object_pose).all(-1) & (np.linalg.norm(object_pose[:, :4], axis=-1) > 0.9)
    valid_object &= np.linalg.norm(object_pose[:, 4:], axis=-1) > 0.01
    valid_mano = np.isfinite(mano_pose).all(-1) & ~np.all(mano_pose == 0, axis=-1)
    lo, hi = _longest_valid(valid_object)

    extrinsics = yaml.full_load(
        (root / "calibration" / f"extrinsics_{meta['extrinsics']}" / "extrinsics.yml").read_text()
    )
    world_T_camera, _ = _table_frame(root, sequence_dir, meta, extrinsics)
    pose = object_pose[lo:hi]
    object_transform = np.tile(np.eye(4), (len(pose), 1, 1))
    from scipy.spatial.transform import Rotation

    object_transform[:, :3, :3] = world_T_camera[:3, :3] @ Rotation.from_quat(pose[:, :4]).as_matrix()
    object_transform[:, :3, 3] = pose[:, 4:] @ world_T_camera[:3, :3].T + world_T_camera[:3, 3]
    center = np.r_[object_transform[0, :2, 3], 0.0]
    object_transform[:, :3, 3] -= center

    calibration = yaml.safe_load(
        (root / "calibration" / f"mano_{meta['mano_calib'][0]}" / "mano.yml").read_text()
    )
    mano = mano_pose[lo:hi]
    observed = valid_mano[lo:hi]
    vertices = np.full((hi - lo, 778, 3), np.nan, np.float32)
    decoded, _ = decode(
        mano_model,
        "right",
        mano[observed, :48],
        mano[observed, 48:51],
        np.asarray(calibration["betas"], dtype=np.float32),
    )
    vertices[observed] = decoded
    vertices = vertices @ world_T_camera[:3, :3].T + world_T_camera[:3, 3] - center
    return object_transform, vertices, lo


def _regions(object_transform, mano_vertices, object_points, finger_masks):
    tree = cKDTree(object_points)
    frames = len(object_transform)
    region = np.zeros((frames, 5, 3), np.float32)
    radius = np.full((frames, 5), CONTACT_RADIUS, np.float32)
    confidence = np.zeros((frames, 5), np.float32)
    minimum_distance = np.full((frames, 5), np.inf, np.float32)
    for frame, transform in enumerate(object_transform):
        if not np.isfinite(mano_vertices[frame]).all():
            continue
        local = (mano_vertices[frame] - transform[:3, 3]) @ transform[:3, :3]
        for finger, mask in enumerate(finger_masks):
            points = local[mask]
            distance, nearest = tree.query(points, workers=1)
            minimum_distance[frame, finger] = float(distance.min())
            weight = np.exp(-np.square(distance / 0.018))
            support = min(1.0, float(weight.sum()) / 3.0)
            confidence[frame, finger] = float(weight.max()) * support
            if weight.sum() > 1e-8:
                selected = object_points[nearest]
                center = np.average(selected, axis=0, weights=weight)
                region[frame, finger] = center
                spread = np.linalg.norm(selected - center, axis=-1)
                radius[frame, finger] = np.clip(np.quantile(spread, 0.75), 0.004, CONTACT_RADIUS)
    return region, radius, confidence, minimum_distance


def _phase_coverage(confidence, distance, floor):
    count = len(confidence)
    contact = np.flatnonzero(distance.min(-1) <= HOI_CONTACT_DISTANCE)
    lift = np.flatnonzero(np.convolve((floor - floor[0] > 0.025).astype(np.int8), np.ones(3), "full")[:count] >= 3)
    contact_start = int(contact[0]) if len(contact) else count
    operation_start = max(contact_start, int(lift[0]) if len(lift) else count)
    phases = {
        "approach": (0, contact_start),
        "contact": (contact_start, operation_start),
        "operation": (operation_start, count),
    }
    result = {}
    valid = confidence.max(-1) >= 0.05
    for name, (start, end) in phases.items():
        size = max(0, end - start)
        coverage = float(valid[start:end].mean()) if size else 0.0
        result[name] = dict(frames=size, valid_frames=int(valid[start:end].sum()), coverage=coverage)
    return result


def prepare_affordance(cfg, split="train", limit=100, names=None):
    """Extract labels before robot preprocessing; failures never consult retargeting."""
    root = Path(cfg.paths.dataset)
    destination = Path(cfg.paths.affordance_cache).resolve() / str(cfg.object_id) / split
    destination.mkdir(parents=True, exist_ok=True)
    selected = list(names or list(sequences(root, split, cfg.object_id))[:limit])
    if not selected:
        raise ValueError(f"no object_id={cfg.object_id} sequences in {split}")
    model_path = Path(cfg.paths.mano_model)
    if not model_path.exists():
        raise FileNotFoundError(f"MANO model is required for independent affordance preprocessing: {model_path}")
    masks = _finger_masks(model_path)
    reports = []
    report_path = destination / "coverage.json"
    previous = {item["source"]: item for item in json.loads(report_path.read_text())} if report_path.exists() else {}
    for name in selected:
        output = destination / (name.replace("/", "__") + ".npz")
        try:
            with np.load(output, allow_pickle=False) as cached:
                if (
                    int(cached["version"]) == REGION_VERSION
                    and "minimum_distance" in cached.files
                    and int(cached["fixed_intent_version"]) == INTENT_VERSION
                    and name in previous
                ):
                    reports.append(previous[name])
                    continue
        except (OSError, KeyError, ValueError):
            pass
        try:
            transform, hand, start = _mano_object_track(root, name, model_path)
            mesh_path = root / "models" / YCB[cfg.object_id - 1] / "textured_simple.obj"
            mesh = trimesh.load(mesh_path, force="mesh", process=False)
            object_points, faces = trimesh.sample.sample_surface(mesh, 8192, seed=cfg.seed)
            region, radius, confidence, distance = _regions(transform, hand, object_points, masks)
            posed_vertices = np.einsum("tij,vj->tvi", transform[:, :3, :3], np.asarray(mesh.vertices)) + transform[:, None, :3, 3]
            floor = posed_vertices[..., 2].min(-1)
            coverage = _phase_coverage(confidence, distance, floor)
            source_time = np.arange(start, start + len(transform), dtype=np.float32) / 30.0
            intent = intersect_contact_regions(
                transform, region, radius, confidence, distance,
                object_points, np.asarray(mesh.face_normals)[faces], source_time,
            )
            report = dict(
                source=name,
                object_id=cfg.object_id,
                frames=len(source_time),
                source_time_start=float(source_time[0]),
                source_time_end=float(source_time[-1]),
                phases=coverage,
                fixed_intent_valid=bool(intent["fixed_intent_valid"]),
                fixed_intent_source_frames=intent["fixed_intent_source_frames"].tolist(),
                fixed_intent_surface_count=intent["fixed_intent_surface_count"].tolist(),
                fixed_intent_constraint_count=intent["fixed_intent_constraint_count"].tolist(),
            )
            np.savez_compressed(
                output,
                version=np.int32(REGION_VERSION),
                object_id=np.int32(cfg.object_id),
                source=np.asarray(name),
                region=region,
                radius=radius,
                confidence=confidence,
                minimum_distance=distance,
                source_time=source_time,
                **intent,
            )
            reports.append(report)
        except (ValueError, FileNotFoundError) as error:
            reports.append(dict(source=name, object_id=cfg.object_id, error=str(error), phases={
                phase: dict(frames=0, valid_frames=0, coverage=0.0)
                for phase in ("approach", "contact", "operation")
            }))
    report_path.write_text(json.dumps(reports, indent=2))
    return dict(
        object_id=cfg.object_id,
        split=split,
        sequences=len(reports),
        usable=sum("error" not in item for item in reports),
        coverage_report=str(report_path),
        clips=reports,
    )
