"""Common surface identities for differentiable geometry and actual collision points."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..data.functional_contact import CONTACT_SCHEMA
from ..models import state as st
from ..robot import InspireKinematics
from ..rotations import apply, conj


class FunctionalSurface(nn.Module):
    def __init__(self, cache, samples_per_region=12):
        super().__init__()
        with np.load(Path(cache) / "surface_inspire.npz") as data:
            if str(data["schema_version"]) != CONTACT_SCHEMA:
                raise ValueError("surface sides required")
            self.link_names = data["link_names"].tolist()
            # Select per-region palmar samples; preserve their exact link-local IDs.
            partition = data["sample_surface_partition"].reshape(-1, 18, 3)
            ids = np.stack(
                [np.argsort(-partition[:, r, 0])[:samples_per_region] for r in range(18)]
            )
            for key, value in dict(
                points=data["sample_points"][ids],
                normals=data["sample_normals"][ids],
                links=data["sample_links"][ids],
                membership=partition[ids, np.arange(18)[:, None], 0],
                supported_mask=data["supported_mask"],
            ).items():
                self.register_buffer(key, torch.as_tensor(value))
        self.fk = InspireKinematics()

    def forward(self, state):
        poses = self.fk.link_poses(state[..., st.WP], state[..., st.WQ], state[..., st.Q])
        p = torch.stack([poses[name][0] for name in self.link_names], -2)
        q = torch.stack([poses[name][1] for name in self.link_names], -2)
        lp, lq = p[..., self.links, :], q[..., self.links, :]
        points = lp + apply(lq, self.points.expand_as(lp))
        normals = apply(lq, self.normals.expand_as(lp))
        inv = conj(state[..., None, None, st.OQ]).expand_as(lq)
        return (apply(inv, points - state[..., None, None, st.OP]), apply(inv, normals))

    def patch_geometry(self, state, patches, confidence):
        points, normals = self(state)
        target = patches[..., :3]
        normal = patches[..., 3:6]
        delta = target[..., None, :, :] - points[..., :, None, :]
        distance = delta.square().sum(-1).clamp_min(1e-12).sqrt()
        outward = (delta * normals[..., :, None, :]).sum(-1) >= -1e-6
        aligned = (normals[..., :, None, :] * normal[..., None, :, :]).sum(-1) < -0.25
        valid = (
            (patches[..., None, :, 6] > 0)
            & (self.membership[..., None] > 0.25)
            & (confidence[..., None, None] > 0.01)
        )
        # Keep a long-range distance gradient even before normal alignment.
        masked = distance.masked_fill(~valid, 10.0)
        weight = torch.softmax(-masked / 0.004, dim=-1)
        per_sample = (weight * masked).sum(-1)
        near_weight = torch.softmax(-per_sample / 0.004, dim=-1)
        gap = (near_weight * per_sample).sum(-1)
        quality = torch.exp(-distance.square() / (2 * 0.008**2)) * valid * outward * aligned
        proximity = quality.amax((-1, -2))
        return gap, proximity


def collision_lookup(model, surface_path, max_distance=0.02):
    """Link-local atlas shared by native and Warp collision readers.

    Matching also requires compatible outward normals. Unmapped collision parts
    remain unknown and cannot certify a target contact.
    """
    with np.load(surface_path) as s:
        names = s["link_names"].tolist()
        links = s["sample_links"]
        body = np.array(
            [
                model.body(names[i]).id
                if names[i] in [model.body(j).name for j in range(model.nbody)]
                else -1
                for i in links
            ]
        )
        return dict(
            body=body.astype(np.int32),
            points=s["sample_points"].astype(np.float32),
            normals=s["sample_normals"].astype(np.float32),
            partition=s["sample_surface_partition"].astype(np.float32),
            max_distance=float(max_distance),
        )


def classify_local(points, normals, body, atlas):
    distance = np.linalg.norm(atlas["points"] - points, axis=-1)
    valid = (atlas["body"] == body) & ((atlas["normals"] * normals).sum(-1) > 0.25)
    distance[~valid] = np.inf
    nearest = int(distance.argmin())
    if distance[nearest] > atlas["max_distance"]:
        return -1, 0.0
    channel = int(atlas["partition"][nearest].argmax())
    return channel, float(atlas["partition"][nearest, channel])
