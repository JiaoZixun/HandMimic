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
    t_move = int(moving[0]) if len(moving) else int(lifted[0])
    t_lift = int(lifted[0])
    task_start = t_lift
    if task_start - t_move > 12:
        raise ValueError("object slides or moves too far before lift")
    if floor[0] > 0.01:
        raise ValueError("object is not resting on the calibrated table")
    # Continue to the last valid source frame; the terminal path is brought to rest.
    start_time = raw["source_time"][task_start]
    local_time = raw["source_time"] - start_time
    keep = local_time >= 0
    local_time = local_time[keep]
    poses = transforms[keep].copy()
    if len(poses) < 8:
        raise ValueError("less than eight object frames after lift anchor")
    quats = Rotation.from_matrix(poses[:, :3, :3]).as_quat()
    raw_velocity = np.gradient(poses[:, :3, 3], local_time, axis=0)
    spline = CubicHermiteSpline(local_time, poses[:, :3, 3], raw_velocity, axis=0)
    rot_spline = RotationSpline(local_time, Rotation.from_quat(quats))
    probe_t = np.linspace(local_time[0], local_time[-1], max(64, len(local_time) * 4))
    v_peak = np.linalg.norm(spline(probe_t, 1), axis=-1).max()
    w_peak = np.linalg.norm(rot_spline(probe_t, 1), axis=-1).max()
    time_scale = max(scale, v_peak / max_linear, w_peak / max_angular)
    horizon = float(local_time[-1] * time_scale)
    times = np.arange(0, horizon + dt * 0.5, dt)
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
        symmetry=np.asarray([0, 0, 1, 0], np.float32),
        landmarks=landmarks,
        time_scale=float(time_scale),
        source_linear_speed_peak=float(v_peak / time_scale),
        source_angular_speed_peak=float(w_peak / time_scale),
        fit_position_rmse=float(np.sqrt(np.mean((spline(local_time) - poses[:, :3, 3]) ** 2))),
        dt=float(dt),
        stop_duration=end_duration,
        floor_min=float(floor.min()),
    )


def prepare_object_reference(cfg, split="train", limit=100, names=None):
    """Build train/val/test caches from DexYCB object poses without MANO or retargeting."""
    dataset = Path(cfg.paths.dataset)
    root = Path(cfg.paths.cache).resolve()
    root.mkdir(parents=True, exist_ok=True)
    selected = list(names or list(sequences(dataset, split, 1))[:limit])
    if not selected:
        raise ValueError(f"no object_id=1 sequences in {split}")
    list_path = root / "split_manifest.json"
    if list_path.exists():
        frozen = json.loads(list_path.read_text())
        for key, values in frozen["splits"].items():
            if key == split and values != selected:
                raise ValueError("source sequence split is frozen; make a new cache for changes")
    else:
        frozen_splits = {key: list(sequences(dataset, key, 1)) for key in ("train", "val", "test")}
        list_path.write_text(
            json.dumps(dict(version=1, object_id=1, splits=frozen_splits), indent=2)
        )
    objdir = root / "objects" / "1"
    objdir.mkdir(parents=True, exist_ok=True)
    mesh_path = dataset / "models" / YCB[0] / "textured_simple.obj"
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    asset_dir = Path(cfg.paths.object_assets) / "1"
    hulls = sorted(asset_dir.glob("hull_*.obj"))
    if not hulls:
        raise FileNotFoundError(f"predecomposed collision hulls required: {asset_dir}")
    if not (objdir / "scene.xml").exists():
        build_scene_xml(hulls, output=objdir / "scene.xml")
    if not (objdir / "surface_mesh.npz").exists():
        geometry_assets(mesh, objdir, cfg.seed)
    surface = trimesh.load(mesh_path, force="mesh", process=False)
    vertices = np.asarray(surface.vertices, np.float32)
    # A compact set of lateral approach landmarks, not human hand poses.
    centers, normals = np.asarray(surface.triangles_center), np.asarray(surface.face_normals)
    side = np.abs(normals[:, 2]) < 0.45
    theta = np.arctan2(centers[side, 1], centers[side, 0])
    candidates = []
    for target in np.linspace(-np.pi, np.pi, 16, endpoint=False):
        ix = np.flatnonzero(side)[np.argmin(np.abs(np.angle(np.exp(1j * (theta - target)))))]
        candidates.append(centers[ix] + 0.08 * normals[ix])
    np.save(objdir / "reach_candidates.npy", np.asarray(candidates, np.float32))
    reports = []
    for name in selected:
        dest = root / split / (name.replace("/", "__") + ".npz")
        if dest.exists():
            with np.load(dest) as d:
                if int(d["version"]) == OBJECT_REFERENCE_VERSION:
                    reports.append(dict(source=name, path=str(dest), reused=True))
                    continue
        try:
            raw = load_object_trajectory(dataset, name)
            if raw["object_id"] != 1:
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
            identity = hashlib.sha256((name + str(raw["source_start"])).encode()).hexdigest()
            data.update(
                version=OBJECT_REFERENCE_VERSION,
                object_id=np.int32(1),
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

    def __init__(self, cache, split="train", device="cpu", dt=0.02):
        self.device = torch.device(device)
        self.clips, self.paths = [], []
        for path in sorted((Path(cache) / split).glob("*.npz")):
            with np.load(path, allow_pickle=False) as source:
                if (
                    int(source["version"]) != OBJECT_REFERENCE_VERSION
                    or int(source["object_id"]) != 1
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
                        "object_id": 1,
                    }
                )
            self.paths.append(str(path))
        if not self.clips:
            raise ValueError(f"no object_reference_v1 clips in {cache}/{split}")
        self.lengths = torch.tensor([len(c["time"]) for c in self.clips], device=device)
        self.dt = dt
        maximum = int(self.lengths.max())

        def padded(name):
            return torch.stack(
                [
                    torch.cat((c[name], c[name][-1:].expand(maximum - len(c[name]), -1)))
                    for c in self.clips
                ]
            )

        self.positions, self.quaternions = padded("position"), padded("quaternion")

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
        obj = Path(cache) / "objects" / "1"
        self.geometry = torch.as_tensor(
            np.concatenate((np.load(obj / "points.npy"), np.load(obj / "normals.npy")), -1).reshape(
                -1
            ),
            device=device,
        )
        self.cache_root = Path(cache)
        self.reach_candidates = torch.as_tensor(
            np.load(obj / "reach_candidates.npy"), device=device
        )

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

        out = self.at(ids, task[..., 7] + offset)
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

    def goals(self, state, ids, task, future=(0.0, 0.1, 0.2, 0.4)):
        from ..models import state as st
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
        return torch.cat((pos_delta, rot_delta, rel_linear, rel_angular), -1)

    def sample(self, count):
        return torch.randint(len(self.clips), (count,), device=self.device)
