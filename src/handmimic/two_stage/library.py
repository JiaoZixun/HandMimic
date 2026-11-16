"""One source clock and object surface for every morphology and training split."""

import json
from pathlib import Path

import numpy as np
import torch

from ..rotations import apply, conj, mul
from . import SCHEMA


class ContactLibrary:
    def __init__(self, cfg, split="train", device=None):
        self.device = torch.device(device or cfg.device)
        self.split = split
        self.cfg = cfg
        root = Path(cfg.cache)
        self.manifest = json.loads((root / "manifest.json").read_text())
        if self.manifest.get("schema_version") != SCHEMA:
            raise ValueError("incompatible two-stage data schema")
        if self.manifest.get("candidate_mode") != cfg.candidate_mode:
            raise ValueError("prepare each E0 representation into its own matching cache")
        self.names = self.manifest["source_splits"][split]
        self.object_dir = Path(cfg.reference_cache) / "objects/1"
        self.clips = []
        self.paths = []
        data = []
        for name in self.names:
            directory = root / split / name.replace("/", "__")
            with (
                np.load(directory / "reference.npz") as r,
                np.load(directory / f"{cfg.hand}.npz") as h,
            ):
                poses = r["object_pose"]
                if h["patches"].shape != (18, cfg.patch_samples, 7):
                    raise ValueError("configured patch sample count differs from prepared cache")
                if not np.allclose(np.diff(r["control_source_time"]), cfg.dt):
                    raise ValueError("configured control clock differs from prepared cache")
                # At most 64 ordered path segments; original timestamps/frame mapping persist.
                indices = np.unique(np.linspace(0, len(poses) - 1, min(65, len(poses))).astype(int))
                rotations = poses[indices, :3, :3]
                from scipy.spatial.transform import Rotation

                quaternions = Rotation.from_matrix(rotations).as_quat()[:, [3, 0, 1, 2]]
                first_q = torch.tensor(quaternions[0], dtype=torch.float32)
                p = torch.tensor(poses[indices, :3, 3], dtype=torch.float32)
                q = torch.tensor(quaternions, dtype=torch.float32)
                inv = conj(first_q).expand(len(p), 4)
                p = apply(inv, p - p[0])
                q = mul(inv, q)
                path = torch.cat((p, q), -1)
                first = poses[0]
                seed = h["wrist_pose_seed"]
                seed_p = (seed[:3, 3] - first[:3, 3]) @ first[:3, :3]
                seed_q = Rotation.from_matrix(first[:3, :3].T @ seed[:3, :3]).as_quat()[
                    [3, 0, 1, 2]
                ]
                data.append(
                    dict(
                        path=path,
                        path_time=torch.tensor(
                            r["control_source_time"][indices] - r["control_source_time"][0],
                            dtype=torch.float32,
                        ),
                        patches=h["patches"].copy(),
                        confidence=h["confidence"].copy(),
                        supported_mask=h["supported_mask"].copy(),
                        reachable=h["reachable"].copy(),
                        covered=bool(h["covered"]),
                        seed=np.r_[seed_p, seed_q],
                    )
                )
                self.clips.append(dict(source_id=name, rest_quaternion=first_q))
                self.paths.append(str(directory / f"{cfg.hand}.npz"))
        if not data:
            raise ValueError(f"empty {split} source split")
        for key in ("patches", "confidence", "supported_mask", "reachable", "covered", "seed"):
            tensor = torch.as_tensor(np.stack([x[key] for x in data]), device=self.device)
            if tensor.is_floating_point():
                tensor = tensor.float()
            setattr(self, key, tensor)
        self.raw_confidence = self.confidence.clone()
        self.confidence = (
            self.confidence * self.reachable * self.supported_mask.reshape(-1, 18, 3)[..., 0]
        )
        self.patches[..., 6] *= (self.confidence > 0.01)[..., None]
        self.lengths = torch.tensor([len(x["path"]) for x in data], device=self.device)
        maximum = int(self.lengths.max())
        self.path = torch.stack(
            [
                torch.cat((x["path"], x["path"][-1:].expand(maximum - len(x["path"]), -1)))
                for x in data
            ]
        ).to(self.device)
        self.path_time = torch.stack(
            [
                torch.cat(
                    (x["path_time"], x["path_time"][-1:].expand(maximum - len(x["path_time"])))
                )
                for x in data
            ]
        ).to(self.device)
        self.source_ids = torch.arange(len(data), device=self.device)
        with np.load(root / "object.npz") as obj:
            points = obj["points"]
            normal = obj["normals"]
            index = np.linspace(0, len(points) - 1, 64).astype(int)
            self.geometry = torch.tensor(
                np.c_[points[index], normal[index]].reshape(1, -1),
                device=self.device,
                dtype=torch.float32,
            )

    def pose(self, ids, index, task):
        from .task import ANCHOR_P, ANCHOR_Q

        index = torch.minimum(index.long().clamp_min(0), self.lengths[ids] - 1)
        local = self.path[ids, index]
        return task[:, ANCHOR_P] + apply(task[:, ANCHOR_Q], local[:, :3]), mul(
            task[:, ANCHOR_Q], local[:, 3:]
        )

    def segment(self, ids, index, task):
        return (*self.pose(ids, index, task), *self.pose(ids, index + 1, task))

    def future(self, state, ids, task):
        from .task import SEGMENT

        inv = conj(state[:, 40:44])
        goals = []
        for offset in (1, 2, 4, 8):
            p, q = self.pose(ids, task[:, SEGMENT].long() + offset, task)
            goals.append(torch.cat((apply(inv, p - state[:, 37:40]), mul(inv, q)), -1))
        return torch.cat(goals, -1)

    def segment_duration(self, ids, index):
        return (
            self.path_time[ids, torch.minimum(index + 1, self.lengths[ids] - 1)]
            - self.path_time[ids, index]
        )
