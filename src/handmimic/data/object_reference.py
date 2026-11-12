"""HOI object-only references and continuous SE(3) trajectory lookup."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation, RotationSpline
import trimesh

from .dexycb import YCB, load_object_trajectory, sequences
from .derived import geometry_assets
from .contact_regions import HOI_CONTACT_DISTANCE
from .contact_intent import INTENT_VERSION
from ..models import state as st
from ..robot import build_scene_xml
from ..schema import OBJECT_REFERENCE_VERSION


def _smooth_reference(raw, vertices, dt, clearance, scale, max_linear, max_angular):
    transforms = raw["raw_T_obj"]
    rest_frames = max(3, min(10, len(transforms) // 8))
    rest_p = np.median(transforms[:rest_frames, :3, 3], axis=0)
    rest_q = Rotation.from_matrix(transforms[:rest_frames, :3, :3]).mean()
    rest = np.eye(4)
    rest[:3, :3], rest[:3, 3] = rest_q.as_matrix(), rest_p
    rel = np.linalg.inv(rest) @ transforms
    transformed = (
        np.einsum("tij,vj->tvi", transforms[:, :3, :3], vertices) + transforms[:, None, :3, 3]
    )
    bottom = transformed[..., 2]
    floor = bottom.min(-1)
    moved_p = np.linalg.norm(rel[:, :3, 3], axis=-1) > 0.008
    moved_r = np.linalg.norm(
        (Rotation.from_matrix(rel[:, :3, :3])).as_rotvec(), axis=-1
    ) > np.deg2rad(4)
    moving = np.flatnonzero(
        np.convolve((moved_p | moved_r).astype(np.int8), np.ones(4), "full")[: len(rel)] >= 4
    )
    lifted = np.flatnonzero(
        np.convolve((floor > clearance).astype(np.int8), np.ones(3), "full")[: len(rel)] >= 3
    )
    if not len(lifted):
        raise ValueError("no sustained object lift in source sequence")
    t_move = max(0, int(moving[0]) - 3) if len(moving) else max(0, int(lifted[0]) - 2)
    t_lift = int(lifted[0])
    # Keep the last stationary frame and the complete lift, rather than starting airborne.
    task_start = max(0, t_move - 1)
    if floor[0] > 0.01:
        raise ValueError("object is not resting on the calibrated table")
    # Continue to the last valid source frame; the terminal path is brought to rest.
    start_time = raw["source_time"][task_start]
    local_time = raw["source_time"] - start_time
    keep = local_time >= 0
    local_time = local_time[keep]
    poses = transforms[keep].copy()
    if len(poses) < 2:
        raise ValueError("less than two object frames after lift anchor")
    quats = Rotation.from_matrix(poses[:, :3, :3]).as_quat()
    raw_velocity = np.gradient(poses[:, :3, 3], local_time, axis=0)
    spline = CubicHermiteSpline(local_time, poses[:, :3, 3], raw_velocity, axis=0)
    rot_spline = RotationSpline(local_time, Rotation.from_quat(quats))
    probe_t = np.linspace(local_time[0], local_time[-1], max(64, len(local_time) * 4))
    v_peak = np.linalg.norm(spline(probe_t, 1), axis=-1).max()
    w_peak = np.linalg.norm(rot_spline(probe_t, 1), axis=-1).max()
    time_scale = max(scale, v_peak / max_linear, w_peak / max_angular)
    horizon = float(local_time[-1] * time_scale)
    times = np.arange(0, np.ceil(horizon / dt) + 1, dtype=np.float64) * dt
    source_t = np.minimum(times / time_scale, local_time[-1])
    positions = spline(source_t)
    # Cubic Hermite endpoint tangent is forced to zero for a quiet terminal hold.
    end_duration = max(0.24, 3 * dt)
    stop = np.arange(dt, end_duration + dt * 0.5, dt)
    if len(stop):
        u = np.clip(stop / end_duration, 0, 1)
        ease = 1 - (3 * u**2 - 2 * u**3)
        positions = np.concatenate(
            (positions, positions[-1] + (positions[-1] - positions[-2]) * ease[:, None]), 0
        )
        times = np.r_[times, times[-1] + stop]
        source_t = np.r_[source_t, np.full(len(stop), local_time[-1])]
    rotations = rot_spline(source_t).as_quat()
    rotations[-len(stop) :] = rotations[-len(stop) - 1] if len(stop) else rotations[-1]
    transforms_s = np.tile(np.eye(4, dtype=np.float64), (len(times), 1, 1))
    transforms_s[:, :3, 3] = positions
    transforms_s[:, :3, :3] = Rotation.from_quat(rotations).as_matrix()
    landmarks = (
        np.linspace(0, len(times) - 1, min(12, max(2, len(times) // 10))).round().astype(np.int32)
    )
    return dict(
        reference_time=times.astype(np.float32),
        reference_position=positions.astype(np.float32),
        reference_quaternion=Rotation.from_matrix(transforms_s[:, :3, :3])
        .as_quat()[:, [3, 0, 1, 2]]
        .astype(np.float32),
        t_raw=np.asarray(raw["source_time"], np.float32),
        T_obj_raw=np.asarray(raw["raw_T_obj"], np.float32),
        rest_transform=rest.astype(np.float32),
        t_move=float(raw["source_time"][t_move]),
        t_lift=float(raw["source_time"][t_lift]),
        t_task_start=float(raw["source_time"][task_start]),
        task_start_index=task_start,
        valid=np.ones(len(times), np.bool_),
        landmarks=landmarks,
        time_scale=float(time_scale),
        source_linear_speed_peak=float(v_peak / time_scale),
        source_angular_speed_peak=float(w_peak / time_scale),
        fit_position_rmse=float(np.sqrt(np.mean((spline(local_time) - poses[:, :3, 3]) ** 2))),
        dt=float(dt),
        stop_duration=end_duration,
        floor_min=float(floor.min()),
    )


def _aligned_labels(raw, reference, points, label_path, dt, grasp_buffer_seconds=0.5):
    """Align independent MANO regions using absolute source timestamps."""
    intent_time = np.arange(
        0,
        float(reference["reference_time"][-1]) + grasp_buffer_seconds + dt * 0.5,
        dt,
        dtype=np.float32,
    )
    if not label_path.exists():
        return dict(
            affordance=np.zeros((len(intent_time), len(points)), np.float32),
            affordance_valid=np.zeros(len(intent_time), np.bool_),
            affordance_anchor=np.zeros((len(intent_time), 5, 3), np.float32),
            affordance_radius=np.zeros((len(intent_time), 5), np.float32),
            affordance_confidence=np.zeros((len(intent_time), 5), np.float32),
            hoi_contact=np.zeros(len(intent_time), np.bool_),
            affordance_time=intent_time,
            label_source="",
            label_sha256="",
        )

    with np.load(label_path, allow_pickle=False) as labels:
        required = ("object_id", "source", "region", "radius", "confidence", "source_time")
        missing = [name for name in required if name not in labels]
        if missing:
            raise ValueError(f"MANO region cache is missing {missing}: {label_path}")
        if int(labels["object_id"]) != raw.get("object_id", 1):
            raise ValueError(f"MANO region object mismatch: {label_path}")
        source_time = reference["t_task_start"] + (
            intent_time - grasp_buffer_seconds
        ) / reference["time_scale"]
        label_time = np.asarray(labels["source_time"], np.float64)
        label_index = np.interp(source_time, label_time, np.arange(len(label_time)))
        anchor_values = np.asarray(labels["region"], np.float32)
        confidence_values = np.asarray(labels["confidence"], np.float32)
        if anchor_values.ndim != 3 or anchor_values.shape[1:] != (5, 3):
            raise ValueError(f"invalid HOI contact anchors: {label_path}")
        if confidence_values.shape != anchor_values.shape[:2]:
            raise ValueError(f"invalid HOI contact confidence: {label_path}")
        if len(anchor_values) < 2:
            raise ValueError(f"HOI contact-intent cache has fewer than two frames: {label_path}")
        lo = np.floor(label_index).astype(np.int64).clip(0, len(anchor_values) - 1)
        hi = np.minimum(lo + 1, len(anchor_values) - 1)
        alpha = np.clip(label_index - np.floor(label_index), 0, 1).astype(np.float32)
        anchor = anchor_values[lo] * (1 - alpha[:, None, None]) + anchor_values[hi] * alpha[:, None, None]
        confidence = confidence_values[lo] * (1 - alpha[:, None]) + confidence_values[hi] * alpha[:, None]
        confidence = np.clip(confidence, 0, 1)
        confidence[(source_time < label_time[0]) | (source_time > label_time[-1])] = 0
        radii = np.asarray(labels["radius"], np.float32)
        radius = radii[lo] * (1 - alpha[:, None]) + radii[hi] * alpha[:, None]
        distance_values = np.asarray(
            labels["minimum_distance"] if "minimum_distance" in labels else np.full(len(label_time), np.inf),
            np.float32,
        )
        if distance_values.shape == (len(label_time), 5):
            distance_values = distance_values.min(-1)
        if distance_values.shape != (len(label_time),):
            raise ValueError(f"invalid HOI hand/object distance: {label_path}")
        valid_distance = np.isfinite(distance_values[lo]) & np.isfinite(distance_values[hi])
        distance = np.full(len(intent_time), np.inf, np.float32)
        distance[valid_distance] = (
            distance_values[lo[valid_distance]] * (1 - alpha[valid_distance])
            + distance_values[hi[valid_distance]] * alpha[valid_distance]
        )
        distance[(source_time < label_time[0]) | (source_time > label_time[-1])] = np.inf
        hoi_contact = np.isfinite(distance) & (distance <= HOI_CONTACT_DISTANCE)
        d2 = ((anchor[:, :, None, :] - points[None, None, :, :]) ** 2).sum(-1)
        local_affordance = confidence[:, :, None] * np.exp(-d2 / (2 * radius[:, :, None] ** 2))
        affordance = 1 - np.prod(1 - np.clip(local_affordance, 0, 1), axis=1)

        affordance_valid = confidence.max(-1) > 0.05
        affordance[~affordance_valid] = 0
        fixed_intent = {name: labels[name].copy() for name in labels.files if name.startswith("fixed_intent_")}
        return dict(
            affordance=affordance.astype(np.float32),
            affordance_valid=affordance_valid,
            affordance_anchor=anchor.astype(np.float32),
            affordance_radius=radius.astype(np.float32),
            affordance_confidence=confidence.astype(np.float32),
            hoi_contact=hoi_contact,
            affordance_time=intent_time,
            label_source=str(labels["source"]),
            label_sha256=hashlib.sha256(label_path.read_bytes()).hexdigest(),
            **fixed_intent,
        )


def prepare_object_reference(cfg, split="train", limit=100, names=None):
    """Build train/val/test caches from DexYCB object poses without MANO or retargeting."""
    dataset = Path(cfg.paths.dataset)
    root = Path(cfg.paths.cache).resolve()
    root.mkdir(parents=True, exist_ok=True)
    object_id = cfg.object_id
    selected = list(names or list(sequences(dataset, split, object_id))[:limit])
    if not selected:
        raise ValueError(f"no object_id={object_id} sequences in {split}")
    list_path = root / "split_manifest.json"
    if list_path.exists():
        frozen = json.loads(list_path.read_text())
        if frozen["object_id"] != object_id:
            raise ValueError("cache object differs from configuration; use a separate cache")
        for key, values in frozen["splits"].items():
            if key == split and values != selected:
                raise ValueError("source sequence split is frozen; make a new cache for changes")
    else:
        frozen_splits = {key: list(sequences(dataset, key, object_id)) for key in ("train", "val", "test")}
        list_path.write_text(
            json.dumps(dict(version=1, object_id=object_id, splits=frozen_splits), indent=2)
        )
    objdir = root / "objects" / str(object_id)
    objdir.mkdir(parents=True, exist_ok=True)
    mesh_path = dataset / "models" / YCB[object_id - 1] / "textured_simple.obj"
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    asset_dir = Path(cfg.paths.object_assets) / str(object_id)
    hulls = sorted(asset_dir.glob("hull_*.obj"))
    if not hulls:
        raise FileNotFoundError(f"predecomposed collision hulls required: {asset_dir}")
    if not (objdir / "scene.xml").exists():
        build_scene_xml(hulls, output=objdir / "scene.xml")
    if not (objdir / "surface_mesh.npz").exists():
        geometry_assets(mesh, objdir, cfg.seed)
    surface = trimesh.load(mesh_path, force="mesh", process=False)
    vertices = np.asarray(surface.vertices, np.float32)
    reports = []
    for name in selected:
        dest = root / split / (name.replace("/", "__") + ".npz")
        label_path = Path(cfg.paths.affordance_cache) / str(object_id) / split / (name.replace("/", "__") + ".npz")
        label_hash = hashlib.sha256(label_path.read_bytes()).hexdigest() if label_path.exists() else ""
        if dest.exists():
            with np.load(dest) as d:
                expected_affordance_frames = len(
                    np.arange(
                        0,
                        float(d["reference_time"][-1])
                        + cfg.grasp_buffer_seconds
                        + cfg.dt * 0.5,
                        cfg.dt,
                        dtype=np.float32,
                    )
                )
                if (
                    int(d["version"]) == OBJECT_REFERENCE_VERSION
                    and len(d["affordance"]) == expected_affordance_frames
                    and str(d["label_sha256"]) == label_hash
                    and (
                        cfg.task != "endpoint_trajectory"
                        or ("fixed_intent_version" in d and int(d["fixed_intent_version"]) == INTENT_VERSION)
                    )
                ):
                    reports.append(dict(source=name, path=str(dest), reused=True))
                    continue
        try:
            raw = load_object_trajectory(dataset, name)
            if raw["object_id"] != object_id:
                raise ValueError(f"object id mismatch: {raw['object_id']}")
            data = _smooth_reference(
                raw,
                vertices,
                cfg.dt,
                cfg.task_start_clearance,
                cfg.reference_time_scale,
                cfg.reference_max_speed,
                cfg.reference_max_angular_speed,
            )
            data.update(
                _aligned_labels(
                    raw,
                    data,
                    np.load(objdir / "points.npy"),
                    label_path,
                    cfg.dt,
                    cfg.grasp_buffer_seconds,
                )
            )
            identity = hashlib.sha256((name + str(raw["source_start"])).encode()).hexdigest()
            data.update(
                version=OBJECT_REFERENCE_VERSION,
                object_id=np.int32(object_id),
                clip_id=identity,
                source_id=name,
                split=split,
                source_start=np.int32(raw["source_start"]),
                source_frame=raw["source_frame"],
                world_T_camera=raw["world_T_camera"].astype(np.float32),
                table_stats=json.dumps(raw["table_stats"], sort_keys=True),
                config_hash=hashlib.sha256(
                    json.dumps(
                        {
                            "dt": cfg.dt,
                            "clearance": cfg.task_start_clearance,
                            "max_linear": cfg.reference_max_speed,
                            "max_angular": cfg.reference_max_angular_speed,
                        },
                        sort_keys=True,
                    ).encode()
                ).hexdigest(),
                reject_reason="",
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest, **data)
            reports.append(
                dict(
                    source=name,
                    path=str(dest),
                    time_scale=data["time_scale"],
                    t_move=data["t_move"],
                    t_lift=data["t_lift"],
                    duration=float(data["reference_time"][-1]),
                )
            )
        except (ValueError, FileNotFoundError) as error:
            reports.append(dict(source=name, reject_reason=str(error)))
    (root / f"prepare_{split}.json").write_text(json.dumps(reports, indent=2))
    if not any("path" in item for item in reports):
        raise RuntimeError(f"no valid object trajectories in {split}")
    return reports


@dataclass
class ObjectReferenceLibrary:
    clips: list[dict]
    paths: list[str]
    device: torch.device

    def __init__(
        self,
        cache,
        split="train",
        device="cpu",
        dt=0.02,
        grasp_buffer_seconds=0.5,
        object_id=1,
        use_affordance=True,
        require_fixed_intent=False,
    ):
        self.device = torch.device(device)
        self.split = split
        self.object_id = object_id
        self.grasp_buffer_seconds = float(grasp_buffer_seconds)
        self.clips, self.paths = [], []
        for path in sorted((Path(cache) / split).glob("*.npz")):
            with np.load(path, allow_pickle=False) as source:
                if (
                    int(source["version"]) != OBJECT_REFERENCE_VERSION
                    or int(source["object_id"]) != object_id
                ):
                    continue
                if abs(float(source["dt"]) - dt) > 1e-7:
                    raise ValueError(f"reference dt mismatch: {path}")
                rest = source["rest_transform"]
                p = (source["reference_position"] - rest[:3, 3]) @ rest[:3, :3]
                q = Rotation.from_matrix(rest[:3, :3]).inv() * Rotation.from_quat(
                    source["reference_quaternion"][:, [1, 2, 3, 0]]
                )
                q = q.as_quat()[:, [3, 0, 1, 2]].astype(np.float32)
                q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(-1) < 0, -1, 1))[:, None]
                if "affordance_confidence" in source:
                    confidence = source["affordance_confidence"]
                    intent_count = len(confidence)
                elif "affordance_anchor" in source:
                    intent_count = len(source["affordance_anchor"])
                    confidence = np.zeros((intent_count, 5), np.float32)
                else:
                    intent_count = len(p)
                    confidence = np.zeros((intent_count, 5), np.float32)

                def intent_value(name, default):
                    return source[name] if name in source else default

                self.clips.append(
                    {
                        "position": torch.as_tensor(p.astype(np.float32), device=device),
                        "quaternion": torch.as_tensor(q, device=device),
                        "rest_quaternion": torch.as_tensor(
                            Rotation.from_matrix(rest[:3, :3])
                            .as_quat()[[3, 0, 1, 2]]
                            .astype(np.float32),
                            device=device,
                        ),
                        "time": torch.as_tensor(source["reference_time"], device=device),
                        "landmarks": torch.as_tensor(
                            source["landmarks"], device=device, dtype=torch.float32
                        ),
                        "source_id": str(source["source_id"]),
                        "object_id": object_id,
                        "affordance": torch.as_tensor(
                            intent_value("affordance", np.zeros((intent_count, 64), np.float32)),
                            device=device,
                        ),
                        "affordance_valid": torch.as_tensor(
                            intent_value("affordance_valid", np.zeros(intent_count, np.bool_)),
                            device=device,
                            dtype=torch.float32,
                        ),
                        "affordance_anchor": torch.as_tensor(
                            intent_value("affordance_anchor", np.zeros((intent_count, 5, 3), np.float32)),
                            device=device,
                        ),
                        "affordance_time": torch.as_tensor(
                            intent_value("affordance_time", np.arange(intent_count, dtype=np.float32) * dt),
                            device=device,
                        ),
                        "t_task_start": float(source["t_task_start"]) if "t_task_start" in source else 0.0,
                        "time_scale": float(source["time_scale"]) if "time_scale" in source else 1.0,
                        "affordance_confidence": torch.as_tensor(
                            confidence,
                            device=device,
                        ),
                        "affordance_radius": torch.as_tensor(
                            intent_value("affordance_radius", np.full((intent_count, 5), 0.025, np.float32)),
                            device=device,
                        ),
                        "hoi_contact": torch.as_tensor(
                            intent_value("hoi_contact", np.zeros(intent_count, np.bool_)),
                            device=device,
                            dtype=torch.bool,
                        ),
                        "label_source": str(source["label_source"]) if "label_source" in source else "",
                        "label_sha256": str(source["label_sha256"]) if "label_sha256" in source else "",
                        "fixed_intent": {
                            name: source[name].copy() for name in source.files if name.startswith("fixed_intent_")
                        },
                    }
                )
            self.paths.append(str(path))
        if not self.clips:
            raise ValueError(f"no current object-reference clips in {cache}/{split}")
        self.lengths = torch.tensor([len(c["time"]) for c in self.clips], device=device)
        self.dt = dt
        maximum = int(self.lengths.max())
        affordance_maximum = max(len(c["affordance"]) for c in self.clips)

        def padded(name, width=maximum):
            return torch.stack(
                [
                    torch.cat(
                        (
                            c[name],
                            c[name][-1:].expand(width - len(c[name]), *c[name].shape[1:]),
                        )
                    )
                    for c in self.clips
                ]
            )

        self.positions, self.quaternions = padded("position"), padded("quaternion")
        self.affordance_lengths = torch.tensor(
            [len(c["affordance"]) for c in self.clips], device=device
        )
        self.affordances = padded("affordance", affordance_maximum)
        self.affordance_anchors = padded("affordance_anchor", affordance_maximum)
        self.affordance_radii = padded("affordance_radius", affordance_maximum)
        self.affordance_confidence = padded("affordance_confidence", affordance_maximum)
        self.affordance_valid = padded("affordance_valid", affordance_maximum)
        if not use_affordance:
            for value in (self.affordances, self.affordance_anchors, self.affordance_radii, self.affordance_confidence, self.affordance_valid):
                value.zero_()
        def tangents(data):
            value = torch.zeros_like(data)
            value[:, 1:-1] = (data[:, 2:] - data[:, :-2]) * 0.5
            value[torch.arange(len(self.clips), device=device), self.lengths - 1] = 0
            return value

        self.position_tangents = tangents(self.positions)
        self.quaternion_tangents = tangents(self.quaternions)
        self.landmark_frames = torch.zeros(len(self.clips), 12, device=device, dtype=torch.long)
        self.landmark_valid = torch.zeros(len(self.clips), 12, device=device)
        for i, c in enumerate(self.clips):
            frames = c["landmarks"].long()[:12]
            self.landmark_frames[i, : len(frames)] = frames
            self.landmark_frames[i, len(frames) :] = frames[-1]
            self.landmark_valid[i, : len(frames)] = 1
        self.max_time = max(float(c["time"][-1]) for c in self.clips)
        obj = Path(cache) / "objects" / str(object_id)
        self.object_dir = obj
        self.geometry = torch.as_tensor(
            np.concatenate((np.load(obj / "points.npy"), np.load(obj / "normals.npy")), -1).reshape(
                -1
            ),
            device=device,
        )
        self.cache_root = Path(cache)
        self.surface_points = torch.as_tensor(np.load(obj / "points.npy"), device=device)
        self.surface_normals = torch.as_tensor(np.load(obj / "normals.npy"), device=device)
        # Static intersection is computed on original HOI frames, before resampling.
        self.fixed_intents = []
        for clip in self.clips:
            intent = clip["fixed_intent"]
            current = int(intent.get("fixed_intent_version", -1)) == INTENT_VERSION
            valid = current and bool(intent.get("fixed_intent_valid", False)) and use_affordance
            if require_fixed_intent and not valid:
                raise ValueError(
                    f"missing/empty HOI contact-to-carry intersection: {clip['source_id']}; "
                    "run prepare-affordance and prepare with the endpoint configuration"
                )
            if not valid:
                intent = dict(
                    fixed_intent_anchor=np.zeros((5, 3), np.float32),
                    fixed_intent_normal=np.zeros((5, 3), np.float32),
                    fixed_intent_radius=np.zeros(5, np.float32),
                    fixed_intent_confidence=np.zeros(5, np.float32),
                    fixed_intent_source_time=np.full(2, -1, np.float64),
                    fixed_intent_source_frames=np.full(2, -1, np.int32),
                    fixed_intent_constraint_count=np.zeros(5, np.int32),
                    fixed_intent_surface_count=np.zeros(5, np.int32),
                )
            for name, shape in (("anchor", (5, 3)), ("normal", (5, 3)),
                                ("radius", (5,)), ("confidence", (5,))):
                value = intent["fixed_intent_" + name]
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError(f"invalid fixed HOI intersection {name}: {clip['source_id']}")
            confidence = intent["fixed_intent_confidence"]
            if valid and confidence.max() < 0.05:
                raise ValueError(f"HOI intersection has no valid contact region: {clip['source_id']}")
            self.fixed_intents.append(intent)
        for name in ("anchor", "normal", "radius", "confidence", "source_time", "source_frames",
                     "constraint_count", "surface_count"):
            value = np.stack([x["fixed_intent_" + name] for x in self.fixed_intents])
            setattr(self, "fixed_intent_" + name, torch.as_tensor(value, device=device))
        self.fixed_intent_score = self.fixed_intent_confidence.amax(-1)
        self._load_hand_reference(cache, split, dt)
        manifest = Path(cache) / "split_manifest.json"
        if manifest.exists():
            splits = json.loads(manifest.read_text())["splits"]
            all_sources = [source for values in splits.values() for source in values]
            if len(set(all_sources)) != len(all_sources):
                raise ValueError("source leakage/duplicates in object-reference split manifest")
            actual = {c["source_id"] for c in self.clips}
            if not actual.issubset(set(splits[split])):
                raise ValueError(f"reference source identity is outside manifest split {split}")
            if require_fixed_intent and actual != set(splits[split]):
                raise ValueError(f"endpoint split {split} is incomplete; inspect prepare reports")

    HAND_REFERENCE_LOOKAHEAD = 5  # control steps (0.1 s at 50 Hz) ahead of the matched frame

    def _load_hand_reference(self, cache, split, dt):
        """Object-frame pre-contact hand path from the retargeted DexYCB clip.

        Uses the retargeted demonstration up to its first paired touch (grasp_frame),
        expressed in the object frame so it follows the simulated object rather than
        the camera frame. The retarget cache is resampled to the control rate in
        prepare.py; a mismatch is rejected instead of silently re-timed.
        """
        from ..robot import InspireKinematics
        from ..models.endpoint_policy import endpoint_observation
        from ..models import state as st

        root = Path(cache).parent / "dexycb" / split
        fk = InspireKinematics()
        paths, lengths, near_states = [], [], []
        for path in self.paths:
            source = root / Path(path).name
            frames = None
            near_state = None
            if source.exists():
                with np.load(source, allow_pickle=False) as data:
                    if abs(float(data["dt"]) - dt) > 1e-8:
                        raise ValueError(f"retarget cache {source} is not at control dt={dt}")
                    all_states = torch.as_tensor(data["raw_states"], dtype=torch.float32)
                    all_confidence = torch.as_tensor(data["raw_reference_confidence"], dtype=torch.float32)
                    grasp = int(data["grasp_frame"])
                # End at the demonstration frame whose fingertips are closest to the
                # fixed HOI intent (searched up to the object leaving the table), so
                # the guidance reaches the contact band. grasp_frame and the intent
                # source frames differ by 10-30 frames on many clips.
                observed = endpoint_observation(all_states, fk)[:, :24]
                moved = (all_states[:, st.OP] - all_states[:1, st.OP]).norm(dim=-1) > 0.01
                lift = int(moved.float().argmax()) if bool(moved.any()) else len(observed) - 1
                limit = min(len(observed), max(grasp, lift) + 1)
                intent = self.fixed_intents[len(paths)]
                anchors = torch.as_tensor(intent["fixed_intent_anchor"], dtype=torch.float32)
                weight = torch.as_tensor(intent["fixed_intent_confidence"], dtype=torch.float32)
                weight = weight * (weight > 0.05)
                error = ((observed[:limit, :15].reshape(-1, 5, 3) - anchors).norm(dim=-1) * weight).sum(-1)
                end = int(error.argmin()) + 1
                frames = torch.cat((observed[:end], all_confidence[:end, None]), -1)
                near_state = all_states[end - 1]
            paths.append(frames)
            near_states.append(near_state)
            lengths.append(0 if frames is None else len(frames))
        width = max(1, max(lengths))
        table = torch.zeros(len(paths), width, 25)
        for index, frames in enumerate(paths):
            if frames is not None:
                table[index, : len(frames)] = frames
                table[index, len(frames):] = frames[-1]
        self.hand_reference = table.to(self.device)
        # Retargeted demonstration state at the end of the hand reference (fingertips
        # in the contact band); used for near-contact training starts.
        self.near_contact_states = near_states
        self.hand_reference_length = torch.tensor(lengths, device=self.device)

    def adapter_demonstrations(self, lag=3):
        """(current, target) retargeted state pairs for adapter shape supervision.

        The retargeted qpos is one valid solution of the redundant endpoint->qpos
        map; supervising drives toward it selects the human-like hand shape that
        FK consistency alone leaves undetermined.
        """
        root = self.cache_root.parent / "dexycb" / self.split
        current, target = [], []
        for path in self.paths:
            source = root / Path(path).name
            if not source.exists():
                continue
            with np.load(source, allow_pickle=False) as data:
                states = torch.as_tensor(data["raw_states"], dtype=torch.float32)
            if len(states) > lag:
                current.append(states[:-lag])
                target.append(states[lag:])
        if not current:
            return None
        return torch.cat(current), torch.cat(target)

    def hand_reference_at(self, ids, endpoints):
        """(tips, palm, palm 6D, valid) matched by palm proximity, then looked ahead."""
        table = self.hand_reference[ids]
        length = self.hand_reference_length[ids]
        distance = (table[..., 15:18] - endpoints[:, None, 15:18]).norm(dim=-1)
        steps = torch.arange(table.shape[1], device=table.device)
        distance = torch.where(steps[None] < length[:, None], distance, torch.inf)
        index = (distance.argmin(-1) + self.HAND_REFERENCE_LOOKAHEAD).minimum((length - 1).clamp_min(0))
        frame = table[torch.arange(len(ids), device=table.device), index]
        valid = (length > 0).to(frame.dtype) * frame[:, 24]
        return frame[:, :15].reshape(-1, 5, 3), frame[:, 15:18], frame[:, 18:24], valid

    def at(self, ids, seconds):
        """Batched C1 quaternion Hermite spline with quiet constant endpoint extension."""
        from ..rotations import normalize, mul, conj

        lengths = self.lengths[ids]
        time = seconds.clamp_min(0).minimum((lengths - 1) * self.dt)
        index = (time / self.dt).floor().long().minimum(lengths - 2)
        u = ((time - index * self.dt) / self.dt)[..., None]
        output = {}
        for key, data, tangent in (
            ("position", self.positions, self.position_tangents),
            ("quaternion", self.quaternions, self.quaternion_tangents),
        ):
            p0, p1 = data[ids, index], data[ids, index + 1]
            m0, m1 = tangent[ids, index], tangent[ids, index + 1]
            value = (
                (2 * u**3 - 3 * u**2 + 1) * p0
                + (u**3 - 2 * u**2 + u) * m0
                + (-2 * u**3 + 3 * u**2) * p1
                + (u**3 - u**2) * m1
            )
            derivative = (
                (6 * u**2 - 6 * u) * p0
                + (3 * u**2 - 4 * u + 1) * m0
                + (-6 * u**2 + 6 * u) * p1
                + (3 * u**2 - 2 * u) * m1
            ) / self.dt
            if key == "quaternion":
                norm = value.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                value = normalize(value)
                derivative = (
                    derivative - value * (value * derivative).sum(-1, keepdim=True)
                ) / norm
                output["angular_velocity"] = 2 * mul(conj(value), derivative)[..., 1:]
            else:
                output["linear_velocity"] = derivative
            output[key] = value
        return output

    def reference(self, ids, task, offset=0.0):
        from ..rotations import apply, mul

        latch = task[..., 9]
        out = self.at(ids, task[..., 7] + offset * latch)
        out["position"] = out["position"] * latch[..., None]
        from ..rotations import normalize
        identity = torch.zeros_like(out["quaternion"])
        identity[..., 0] = 1
        out["quaternion"] = normalize(identity * (1 - latch[..., None]) + out["quaternion"] * latch[..., None])
        out["linear_velocity"] = out["linear_velocity"] * latch[..., None]
        out["angular_velocity"] = out["angular_velocity"] * latch[..., None]
        q = task[..., 3:7]
        out["position"] = task[..., :3] + apply(q, out["position"])
        out["quaternion"] = mul(q, out["quaternion"])
        out["linear_velocity"] = apply(q, out["linear_velocity"])
        out["angular_velocity"] = apply(out["quaternion"], out["angular_velocity"])
        return out

    def landmarks(self, ids, task):
        from ..rotations import apply, mul

        frames = self.landmark_frames[ids]
        q = task[..., None, 3:7].expand(*frames.shape, 4)
        p = self.positions[ids[..., None], frames]
        r = self.quaternions[ids[..., None], frames]
        return dict(
            position=task[..., None, :3] + apply(q, p),
            quaternion=mul(q, r),
            time=frames * self.dt,
            valid=self.landmark_valid[ids],
        )

    def affordance_at(self, ids, seconds):
        lengths = self.affordance_lengths[ids]
        time = seconds.clamp_min(0).minimum((lengths - 1) * self.dt)
        index = (time / self.dt).floor().long().minimum((lengths - 2).clamp_min(0))
        nxt = (index + 1).minimum(lengths - 1)
        alpha = (time / self.dt - index).clamp(0, 1)
        field = self.affordances[ids, index] * (1 - alpha[..., None]) + self.affordances[
            ids, nxt
        ] * alpha[..., None]
        anchors = self.affordance_anchors[ids, index] * (1 - alpha[..., None, None]) + self.affordance_anchors[
            ids, nxt
        ] * alpha[..., None, None]
        confidence = self.affordance_confidence[ids, index] * (1 - alpha[..., None]) + self.affordance_confidence[
            ids, nxt
        ] * alpha[..., None]
        valid = self.affordance_valid[ids, index] * (1 - alpha) + self.affordance_valid[
            ids, nxt
        ] * alpha
        return dict(
            field=field,
            anchor=anchors,
            confidence=confidence,
            valid=valid.clamp(0, 1),
        )

    def goals(self, state, ids, task, future=(0.0, 0.1, 0.2, 0.4)):
        from ..rotations import apply, conj, mul, rot6d

        offsets = state.new_tensor(future)
        ref = self.reference(
            ids[:, None].expand(-1, len(future)),
            task[:, None].expand(-1, len(future), -1),
            offsets[None],
        )
        qi = conj(state[:, st.WQ])[:, None].expand(-1, len(future), -1)
        pos_delta = apply(qi, ref["position"] - state[:, None, st.WP])
        rot_delta = rot6d(mul(qi, ref["quaternion"]))
        rel_linear = apply(qi, ref["linear_velocity"])
        rel_angular = apply(qi, ref["angular_velocity"])
        affordance = self.affordance_at(
            ids[:, None].expand(-1, len(future)),
            self.affordance_seconds(task)[:, None] + offsets * task[:, None, 9],
        )
        anchor_world = ref["position"][..., None, :] + apply(
            ref["quaternion"][..., None, :].expand(-1, -1, 5, -1), affordance["anchor"]
        )
        anchor_relative = apply(
            qi[..., None, :].expand(-1, -1, 5, -1),
            anchor_world - state[:, st.WP][:, None, None, :],
        )
        aff_features = torch.cat(
            (
                anchor_relative.flatten(-2),
                affordance["confidence"],
                affordance["valid"][..., None],
            ),
            -1,
        )
        return torch.cat(
            (
                pos_delta,
                rot_delta,
                rel_linear,
                rel_angular,
                aff_features,
            ),
            -1,
        )

    def endpoint_goals(self, state, ids, task, future=(0.0, 0.1, 0.2, 0.4)):
        """Morphology-independent object path and one fixed HOI contact frame."""
        from ..rotations import apply, conj, mul, rot6d

        offsets = state.new_tensor(future)
        # Show the planned object motion even before lifting, so the learned
        # contact strategy can depend on the upcoming task. Reward clock stays gated.
        goal_task = task.clone()
        goal_task[..., 9] = 1
        ref = self.reference(
            ids[:, None].expand(-1, len(future)),
            goal_task[:, None].expand(-1, len(future), -1),
            offsets[None],
        )
        inv = conj(state[:, st.OQ])[:, None].expand(-1, len(future), -1)
        position = apply(inv, ref["position"] - state[:, None, st.OP])
        rotation = rot6d(mul(inv, ref["quaternion"]))
        linear = apply(inv, ref["linear_velocity"])
        angular = apply(inv, ref["angular_velocity"])
        path = torch.cat((position, rotation, linear, angular), -1)
        intent = torch.cat((
            self.fixed_intent_anchor[ids].flatten(-2),
            self.fixed_intent_normal[ids].flatten(-2),
            self.fixed_intent_radius[ids],
            self.fixed_intent_confidence[ids],
        ), -1)
        return torch.cat((path, intent[:, None].expand(-1, len(future), -1)), -1)

    def sample(self, count):
        return torch.randint(len(self.clips), (count,), device=self.device)

    def affordance_seconds(self, task):
        preparation = task[..., 8].clamp(max=self.grasp_buffer_seconds)
        return preparation * (1 - task[..., 9]) + (self.grasp_buffer_seconds + task[..., 7]) * task[..., 9]
