"""Persistent object-frame region/patch edges, grouped by original source sequence."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree, ConvexHull
from scipy.spatial.transform import Rotation, Slerp
import trimesh

from ..data.functional_contact import CONTACT_SCHEMA, object_contact_field, vertex_normals
from . import SCHEMA


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resample_pose(times, poses, target_times):
    """Synchronize translation and SO(3) before control-step/event subsampling."""
    times, target_times = np.asarray(times), np.asarray(target_times)
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("pose timestamps must be strictly increasing")
    if target_times.min() < times[0] - 1e-8 or target_times.max() > times[-1] + 1e-8:
        raise ValueError("resampling must remain inside observed source time")
    target_times = np.clip(target_times, times[0], times[-1])
    out = np.broadcast_to(np.eye(4), (len(target_times), 4, 4)).copy()
    out[:, :3, 3] = np.stack([np.interp(target_times, times, poses[:, k, 3]) for k in range(3)], -1)
    out[:, :3, :3] = Slerp(times, Rotation.from_matrix(poses[:, :3, :3]))(target_times).as_matrix()
    return out.astype(np.float32)


def contact_intervals(field, times, threshold=0.35, minimum_frames=3):
    """Dense input already stores C[t, object_point_id, surface_channel]."""
    if field.shape[-1] != 54:
        raise ValueError("full P/L/D evidence required")
    active = field.reshape(len(field), -1, 18, 3)[..., 0].max(1) >= threshold
    intervals = []
    for region in range(18):
        padded = np.r_[False, active[:, region], False].astype(int)
        starts, ends = np.flatnonzero(np.diff(padded) == 1), np.flatnonzero(np.diff(padded) == -1)
        for start, end in zip(starts, ends):
            if end - start >= minimum_frames:
                intervals.append(
                    (region, int(start), int(end), float(times[start]), float(times[end - 1]))
                )
    return intervals


def extract_patches(field, points, normals, times, cfg):
    """Local connected-distance patches; never average points across opposite sides."""
    intervals = contact_intervals(field, times, cfg.patch_threshold, cfg.minimum_patch_frames)
    palmar = field.reshape(len(field), len(points), 18, 3)[..., 0].astype(np.float32)
    edges = []
    for region, start, end, t0, t1 in intervals:
        values = palmar[start:end, :, region]
        # Persistence and temporal stability downweight one-frame penetration evidence.
        mass = values.mean(0) * (values >= cfg.patch_threshold).mean(0)
        center = int(mass.argmax())
        spatial = np.linalg.norm(points - points[center], axis=-1)
        aligned = normals @ normals[center] > 0.25
        ids = np.flatnonzero((spatial <= cfg.patch_radius) & aligned & (mass > 0.02))
        if not len(ids):
            continue
        ids = ids[np.argsort(-mass[ids])[: cfg.patch_samples]]
        confidence = float(np.clip(mass[ids].mean() / (1 + values[:, ids].std()), 0, 1))
        edges.append(
            dict(
                region=region,
                start=start,
                end=end,
                t0=t0,
                t1=t1,
                ids=ids,
                weights=mass[ids],
                confidence=confidence,
            )
        )
    return edges


def candidates_for_hand(edges, actual_field, sample_partition, support, cfg):
    """Same-function substitutions need measured FK proximity; no invented reachability."""
    patch = np.zeros((18, cfg.patch_samples, 7), np.float32)
    object_ids = np.full((18, cfg.patch_samples), -1, np.int32)
    source_regions = np.full(18, -1, np.int32)
    confidence = np.zeros(18, np.float32)
    reachable = np.zeros(18, bool)
    actual = actual_field.reshape(len(actual_field), -1, 18, 3)[..., 0]
    # The best single persistent event is retained per robot region. Full intervals
    # are stored separately; the policy's goal stays fixed during a grasp attempt.
    for region in range(18):
        if not support.reshape(18, 3)[region, 0]:
            continue
        options = []
        for edge in edges:
            source = edge["region"]
            same = source == region
            functional = (
                (source < 3 and region < 3)
                or (3 <= source < 15 and 3 <= region < 15)
                or (15 <= source and 15 <= region)
            )
            if not same and not (cfg.candidate_mode != "strict" and functional):
                continue
            observed = actual[edge["start"] : edge["end"], edge["ids"], region]
            score = float(observed.max(1).mean())
            # A region must physically exist and have nonzero sampled palmar area.
            has_surface = sample_partition[:, region * 3].max(initial=0) > 0.1
            options.append(
                (edge["confidence"] * score * (1 if same else 0.8), score, has_surface, edge)
            )
        if not options:
            continue
        _, score, has_surface, edge = max(options, key=lambda x: x[0])
        n = len(edge["ids"])
        object_ids[region, :n] = edge["ids"]
        confidence[region] = edge["confidence"] * min(1.0, score / 0.25)
        reachable[region] = has_surface and score >= 0.05
        source_regions[region] = edge["region"]
        patch[region, :n, 6] = edge["weights"] / edge["weights"].max()
    return patch, object_ids, source_regions, confidence, reachable


def ablate_candidates(patch, ids, mapping, confidence, reachable, actual_field, support, mode):
    """Keep point IDs and evidence consistent when E0 changes the correspondence."""
    available = np.flatnonzero((confidence > 0) & support.reshape(18, 3)[:, 0])
    if mode == "shuffled" and len(available) > 1:
        perm = np.roll(available, 1)
        patch[available], ids[available], mapping[available], confidence[available] = (
            patch[perm],
            ids[perm],
            mapping[perm],
            confidence[perm],
        )
    elif mode == "union" and len(available):
        valid = (ids >= 0) & (patch[..., 6] > 0)
        union, union_ids = patch[valid], ids[valid]
        _, unique = np.unique(union_ids, return_index=True)
        selected = unique[np.linspace(0, len(unique) - 1, patch.shape[1]).astype(int)]
        union, union_ids = union[selected].copy(), union_ids[selected].copy()
        score = float(confidence[available].mean())
        patch[:] = 0
        ids[:] = -1
        mapping[:] = -1
        confidence[:] = 0
        for r in np.flatnonzero(support.reshape(18, 3)[:, 0]):
            patch[r], ids[r], mapping[r], confidence[r] = union, union_ids, -2, score
    else:
        return patch, ids, mapping, confidence, reachable
    # Reachability belongs to the destination region after a correspondence edit.
    palmar = actual_field.reshape(len(actual_field), -1, 18, 3)[..., 0]
    reachable[:] = False
    for r in range(18):
        valid = (ids[r] >= 0) & (patch[r, :, 6] > 0)
        if support.reshape(18, 3)[r, 0] and valid.any():
            reachable[r] = palmar[:, ids[r, valid], r].max() >= 0.05
    return patch, ids, mapping, confidence, reachable


def candidate_penetration(surface, poses, object_pose, equations):
    """Conservative convex-object proxy; exact collisions are checked online."""
    from ..data.morphology import transform

    points = transform(surface["sample_points"], poses, surface["sample_links"])
    local = (points - object_pose[:3, 3]) @ object_pose[:3, :3]
    signed = np.concatenate(
        [
            (chunk @ equations[:, :3].T + equations[:, 3]).max(-1)
            for chunk in np.array_split(local, max(1, len(local) // 256))
        ]
    )
    return float(np.maximum(-signed, 0).max(initial=0))


def prepare(cfg):
    source, output = Path(cfg.functional_cache), Path(cfg.cache)
    report = json.loads((source / "report.json").read_text())
    if report["schema_version"] != CONTACT_SCHEMA:
        raise ValueError("regenerate functional_surface_v2 labels first")
    manifest = json.loads((Path(cfg.reference_cache) / "split_manifest.json").read_text())
    membership = {}
    for split, names in manifest["splits"].items():
        for name in names:
            if name in membership:
                raise ValueError("source sequence appears in multiple splits")
            membership[name] = split
    if {c["source"] for c in report["clips"]} != set(membership):
        raise ValueError("functional and object-reference source sets differ")
    output.mkdir(parents=True, exist_ok=True)
    with np.load(source / "surfaces/object.npz") as obj:
        points = obj["points"].copy()
    # Normals refer to the original object mesh rather than nearest render vertices.
    mesh_path = Path(report["config"]["dataset"]) / "models/002_master_chef_can/textured_simple.obj"
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    trimesh.repair.fix_normals(mesh, multibody=True)
    dense, face_ids = trimesh.sample.sample_surface(mesh, 65536, seed=1729)
    faces = face_ids[cKDTree(dense).query(points)[1]]
    normals = mesh.face_normals[faces].astype(np.float32)
    convex_equations = ConvexHull(mesh.vertices).equations
    np.savez_compressed(
        output / "object.npz",
        points=points,
        normals=normals,
        point_id=np.arange(len(points)),
        area_weights=np.full(len(points), mesh.area / len(points)),
    )
    hand_names = list(report["config"]["hands"])
    summary = {
        hand: dict(events=0, covered=0, low_confidence=0, unreachable=0, candidate_regions=0)
        for hand in hand_names
    }
    hashes = {str(source / "report.json"): sha256(source / "report.json")}
    for hand in hand_names:
        with np.load(source / "surfaces" / f"{hand}.npz") as s:
            data = {k: s[k] for k in s.files}
        data["supported_mask"] = np.repeat(data["support_mask"], 3)
        np.savez_compressed(output / f"surface_{hand}.npz", **data)
    for clip in report["clips"]:
        name, split = clip["source"], clip["split"]
        if membership[name] != split:
            raise ValueError(f"split mismatch for {name}")
        src = source / "sequences" / name.split("/")[-1]
        dest = output / split / name.replace("/", "__")
        dest.mkdir(parents=True, exist_ok=True)
        with np.load(src / "mano.npz") as mano:
            frames = mano["source_frames"].copy()
            times = frames.astype(np.float64) / 30
            field = mano["object_surface_field"].copy()
            object_pose = mano["object_pose"].copy()
            # Tighten the existing outside-halfspace gate with actual object
            # normals. This is preprocessing only, with no robot/policy fitting.
            refined = []
            for t, vertices in enumerate(mano["vertices"]):
                tris = vertices[mano["faces"][mano["sample_faces"]]]
                samples = np.einsum("ni,nij->nj", mano["sample_bary"], tris)
                vn = vertex_normals(vertices, mano["faces"])
                ns = np.einsum(
                    "ni,nij->nj", mano["sample_bary"], vn[mano["faces"][mano["sample_faces"]]]
                )
                ns /= np.linalg.norm(ns, axis=-1, keepdims=True).clip(1e-12)
                rotation = object_pose[t, :3, :3]
                local = (samples - object_pose[t, :3, 3]) @ rotation
                refined.append(
                    object_contact_field(
                        points,
                        local,
                        mano["sample_surface_partition"],
                        report["config"]["sigma_m"],
                        hand_normals=ns @ rotation,
                        object_normals=normals,
                    )
                )
            field = np.asarray(refined, np.float16)
        edges = extract_patches(field, points, normals, times, cfg)
        # The source clock is retained independently of reparameterized path time.
        control_time = np.arange(times[0], times[-1] + 1e-9, cfg.dt)
        path = resample_pose(times, object_pose, control_time)
        frame_index = np.interp(control_time, times, frames)
        np.savez_compressed(
            dest / "reference.npz",
            schema_version=SCHEMA,
            source_id=name,
            split=split,
            object_id=1,
            source_time=times,
            source_frames=frames,
            control_source_time=control_time,
            control_source_frame=frame_index,
            object_pose=path,
            initial_pose=path[0],
            source_coordinate="DexYCB world",
            edge_region=np.array([e["region"] for e in edges], np.int32),
            edge_interval=np.array([[e["t0"], e["t1"]] for e in edges]).reshape(-1, 2),
            edge_point_ids=np.array(
                [
                    np.pad(e["ids"], (0, cfg.patch_samples - len(e["ids"])), constant_values=-1)
                    for e in edges
                ],
                np.int32,
            ).reshape(-1, cfg.patch_samples),
            edge_confidence=np.array([e["confidence"] for e in edges]),
            edge_weights=np.array(
                [np.pad(e["weights"], (0, cfg.patch_samples - len(e["weights"]))) for e in edges],
                np.float32,
            ).reshape(-1, cfg.patch_samples),
        )
        for hand in hand_names:
            with np.load(output / f"surface_{hand}.npz") as s:
                support, sample = s["supported_mask"], s["sample_surface_partition"]
                candidate_surface = {k: s[k] for k in ("sample_points", "sample_links")}
            with np.load(src / f"{hand}.npz") as actual:
                actual_field = actual["object_surface_field"]
                patch, ids, mapping, confidence, reachable = candidates_for_hand(
                    edges, actual_field, sample, support, cfg
                )
                poses, qpos = actual["poses"].copy(), actual["qpos"].copy()
                collision_ok = (
                    np.isfinite(poses).all() and float(actual["max_limit_violation"]) < 1e-6
                )
            valid = ids >= 0
            patch[valid, :3] = points[ids[valid]]
            patch[valid, 3:6] = normals[ids[valid]]
            patch, ids, mapping, confidence, reachable = ablate_candidates(
                patch,
                ids,
                mapping,
                confidence,
                reachable,
                actual_field,
                support,
                cfg.candidate_mode,
            )
            # Candidate functions must be reachable concurrently, rather than at
            # unrelated times in the retargeted demonstration.
            strength = np.zeros((len(actual_field), 18), np.float32)
            palmar = actual_field.reshape(len(actual_field), -1, 18, 3)[..., 0]
            for r in range(18):
                if reachable[r] and (ids[r] >= 0).any():
                    strength[:, r] = palmar[:, ids[r, ids[r] >= 0], r].max(-1)
            simultaneous = (strength[:, :3].max(-1) >= 0.05) & (strength[:, 3:15].max(-1) >= 0.05)
            selected_frames = np.flatnonzero(simultaneous)
            penetration = np.array(
                [
                    candidate_penetration(
                        candidate_surface, poses[t], object_pose[t], convex_equations
                    )
                    for t in selected_frames
                ],
                np.float32,
            )
            collision_free = selected_frames[penetration <= cfg.max_penetration]
            covered = bool(len(collision_free) and collision_ok)
            meta = summary[hand]
            meta["events"] += 1
            meta["covered"] += int(covered)
            meta["candidate_regions"] += int((confidence > 0).sum())
            meta["low_confidence"] += int(((confidence > 0) & (confidence < 0.2)).sum())
            meta["unreachable"] += int(((confidence > 0) & ~reachable).sum())
            np.savez_compressed(
                dest / f"{hand}.npz",
                schema_version=SCHEMA,
                source_id=name,
                split=split,
                supported_mask=support,
                patches=patch,
                object_point_ids=ids,
                source_region=mapping,
                confidence=confidence,
                reachable=reachable,
                covered=covered,
                wrist_pose_seed=poses[0, 0],
                candidate_qpos=qpos,
                candidate_link_poses=poses,
                simultaneous_candidate_frames=np.flatnonzero(simultaneous),
                candidate_penetration_m=penetration,
                collision_filtered_candidate_frames=collision_free,
                collision_check="joint limits, concurrent FK proximity, sampled hand vs convex object penetration; exact self/table contacts checked online",
                closure_check="online actual drive margin",
                candidate_mode=cfg.candidate_mode,
            )
            hashes[str(src / f"{hand}.npz")] = sha256(src / f"{hand}.npz")
        hashes[str(src / "mano.npz")] = sha256(src / "mano.npz")
    result = dict(
        schema_version=SCHEMA,
        source_splits=manifest["splits"],
        hands=summary,
        candidate_mode=cfg.candidate_mode,
        source_sha256=hashes,
        representation="source object_surface_field[T,N,54] plus interval/point edges",
        normal_gate="MANO outside halfspace and opposing hand/object normals; online collision normals independently checked",
        coverage_semantics="coarse concurrent FK and convex penetration candidate coverage; not physical grasp success",
        physics_validated=False,
        training_started=False,
    )
    (output / "manifest.json").write_text(json.dumps(result, indent=2))
    return result
