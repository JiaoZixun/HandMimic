"""Collision-derived P/L/D labels; joint contact is measured within each substep."""

import mujoco
import numpy as np
import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn

from ..envs.contacts import _point_velocity, _velocity
from .surface import collision_lookup, classify_local


class RegionContacts:
    def __init__(self, env, surface_path):
        self.env = env
        self.atlas = collision_lookup(env.model, surface_path, env.cfg.max_mapping_distance)
        self.loads = torch.zeros(env.n, env.substeps, 54, device=env.device)
        self.matched = torch.zeros_like(self.loads)
        self.speeds = torch.zeros_like(self.loads)
        self.unknown = torch.zeros(env.n, device=env.device)
        self.self_load = torch.zeros_like(self.unknown)
        self.patches = torch.zeros(env.n, 18, env.cfg.patch_samples, 7, device=env.device)
        if env.backend == "warp":
            for name in ("points", "normals"):
                setattr(
                    self,
                    f"wp_{name}",
                    wp.array(self.atlas[name], dtype=wp.vec3, device=str(env.device)),
                )
            self.wp_body = wp.array(self.atlas["body"], dtype=wp.int32, device=str(env.device))
            labels = self.atlas["partition"].argmax(-1).astype(np.int32)
            self.wp_channel = wp.array(labels, dtype=wp.int32, device=str(env.device))
            self.wp_membership = wp.array(
                self.atlas["partition"].max(-1), dtype=float, device=str(env.device)
            )
            self.wp_bodies = wp.array(
                env.model.geom_bodyid.astype(np.int32), dtype=wp.int32, device=str(env.device)
            )
            self.wp_roots = wp.array(
                env.model.body_rootid.astype(np.int32), dtype=wp.int32, device=str(env.device)
            )

    def clear(self):
        self.loads.zero_()
        self.matched.zero_()
        self.speeds.zero_()
        self.unknown.zero_()
        self.self_load.zero_()
        self.index = 0

    def collect(self):
        e = self.env
        if e.backend == "native":
            for w, d in enumerate(e.datas):
                for ci, c in enumerate(d.contact[: d.ncon]):
                    a, b = e.model.geom_bodyid[c.geom1], e.model.geom_bodyid[c.geom2]
                    force = np.zeros(6)
                    mujoco.mj_contactForce(e.model, d, ci, force)
                    load = max(0.0, force[0])
                    if a != e.obj and b != e.obj:
                        if a > 0 and b > 0 and a != b:
                            self.self_load[w] += load / e.substeps
                        continue
                    body = b if a == e.obj else a
                    if body == 0:
                        continue
                    axis = c.frame.reshape(3, 3)[0]
                    # Axis points geom1 -> geom2; outward normal of the hand points to object.
                    normal = -axis if a == e.obj else axis
                    local = (c.pos - d.xpos[body]) @ d.xmat[body].reshape(3, 3)
                    local_n = normal @ d.xmat[body].reshape(3, 3)
                    channel, membership = classify_local(local, local_n, body, self.atlas)
                    if channel < 0:
                        self.unknown[w] += load / e.substeps
                        continue
                    load *= membership
                    self.loads[w, self.index, channel] += load
                    rel = _point_velocity(e.model, d, body, c.pos) - _point_velocity(
                        e.model, d, e.obj, c.pos
                    )
                    self.speeds[w, self.index, channel] += load * np.linalg.norm(rel)
                    object_local = (c.pos - d.xpos[e.obj]) @ d.xmat[e.obj].reshape(3, 3)
                    patch = self.patches[w, channel // 3].cpu().numpy()
                    delta = np.linalg.norm(patch[:, :3] - object_local, axis=-1)
                    object_n = (-normal) @ d.xmat[e.obj].reshape(3, 3)
                    valid = (patch[:, 6] > 0) & ((patch[:, 3:6] * object_n).sum(-1) > 0.25)
                    if np.any(valid & (delta <= e.cfg.patch_radius)):
                        self.matched[w, self.index, channel] += load
        else:
            d = e.sim.wp_data
            wp.launch(
                _classify,
                dim=d.naconmax,
                inputs=[
                    d.nacon,
                    d.contact.worldid,
                    d.contact.geom,
                    d.contact.pos,
                    d.contact.frame,
                    d.contact.friction,
                    d.contact.dim,
                    d.contact.efc_address,
                    d.efc.force,
                    d.njmax,
                    int(e.model.opt.cone),
                    self.wp_bodies,
                    self.wp_roots,
                    d.xpos,
                    d.xmat,
                    d.cvel,
                    d.subtree_com,
                    e.obj,
                    self.wp_body,
                    self.wp_points,
                    self.wp_normals,
                    self.wp_channel,
                    self.wp_membership,
                    len(self.atlas["body"]),
                    float(e.cfg.max_mapping_distance),
                    wp.from_torch(self.patches),
                    e.cfg.patch_samples,
                    float(e.cfg.patch_radius),
                    self.index,
                    wp.from_torch(self.loads),
                    wp.from_torch(self.matched),
                    wp.from_torch(self.speeds),
                    wp.from_torch(self.unknown),
                    wp.from_torch(self.self_load),
                    e.substeps,
                ],
                device=str(e.device),
            )
        self.index += 1

    def read(self):
        threshold = (
            self.env.cfg.contact_min_weight * float(self.env.model.body_mass[self.env.obj]) * 9.81
        )
        palmar = self.matched[..., 0::3]
        # Both necessary functions must occur in the very same physics substep.
        common = (palmar[..., :3].sum(-1) > threshold) & (palmar[..., 3:15].sum(-1) > threshold)
        all_palmar = self.loads[..., 0::3]
        surface_common = (all_palmar[..., :3].sum(-1) > threshold) & (
            all_palmar[..., 3:15].sum(-1) > threshold
        )
        speed = self.speeds.sum((-1, -2)) / self.loads.sum((-1, -2)).clamp_min(1e-8)
        return dict(
            surface_load=self.loads.mean(1),
            target_surface_load=self.matched.mean(1),
            surface_substep_load=self.loads.clone(),
            target_substep_load=self.matched.clone(),
            target_common_fraction=common.float().mean(-1),
            surface_common_fraction=surface_common.float().mean(-1),
            relative_contact_speed=speed,
            unknown_contact_load=self.unknown.clone(),
            self_collision_load=self.self_load.clone(),
        )


@wp.kernel
def _classify(
    n: wp.array(dtype=wp.int32),
    world: wp.array(dtype=wp.int32),
    geom: wp.array(dtype=wp.vec2i),
    pos: wp.array(dtype=wp.vec3),
    frame: wp.array(dtype=wp.mat33),
    friction: wp.array(dtype=wp.types.vector(length=5, dtype=wp.float32)),
    dim: wp.array(dtype=wp.int32),
    adr: wp.array2d(dtype=wp.int32),
    efc: wp.array2d(dtype=wp.float32),
    njmax: int,
    cone: int,
    bodies: wp.array(dtype=wp.int32),
    roots: wp.array(dtype=wp.int32),
    xpos: wp.array2d(dtype=wp.vec3),
    xmat: wp.array2d(dtype=wp.mat33),
    cvel: wp.array2d(dtype=wp.spatial_vector),
    subtree: wp.array2d(dtype=wp.vec3),
    obj: int,
    atlas_body: wp.array(dtype=wp.int32),
    points: wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
    channels: wp.array(dtype=wp.int32),
    membership: wp.array(dtype=float),
    count: int,
    max_distance: float,
    patches: wp.array4d(dtype=float),
    patch_count: int,
    radius: float,
    index: int,
    loads: wp.array3d(dtype=float),
    matched: wp.array3d(dtype=float),
    speeds: wp.array3d(dtype=float),
    unknown: wp.array(dtype=float),
    self_load: wp.array(dtype=float),
    substeps: int,
):
    i = wp.tid()
    if i >= n[0]:
        return
    g = geom[i]
    if g[0] < 0 or g[1] < 0:
        return
    a, b, w = bodies[g[0]], bodies[g[1]], world[i]
    force = contact_force_fn(cone, frame, friction, dim, adr, efc, njmax, n, w, i, False)
    load = wp.max(0.0, force[0])
    if a != obj and b != obj:
        if a > 0 and b > 0 and a != b:
            wp.atomic_add(self_load, w, load / float(substeps))
        return
    body = a
    sign = float(1.0)
    if a == obj:
        body = b
        sign = -1.0
    if body == 0:
        return
    axis = wp.vec3(frame[i][0, 0], frame[i][0, 1], frame[i][0, 2]) * sign
    local = (pos[i] - xpos[w, body]) @ xmat[w, body]
    local_n = axis @ xmat[w, body]
    best = float(max_distance * max_distance)
    nearest = int(-1)
    for j in range(count):
        if atlas_body[j] == body and wp.dot(normals[j], local_n) > 0.25:
            dd = wp.length_sq(points[j] - local)
            if dd < best:
                best = dd
                nearest = j
    if nearest < 0:
        wp.atomic_add(unknown, w, load / float(substeps))
        return
    channel = channels[nearest]
    load = load * membership[nearest]
    wp.atomic_add(loads, w, index, channel, load)
    relative = _velocity(cvel[w, body], pos[i], subtree[w, roots[body]]) - _velocity(
        cvel[w, obj], pos[i], subtree[w, roots[obj]]
    )
    wp.atomic_add(speeds, w, index, channel, load * wp.length(relative))
    object_p = (pos[i] - xpos[w, obj]) @ xmat[w, obj]
    object_n = (-axis) @ xmat[w, obj]
    ok = bool(False)
    region = channel // 3
    for j in range(patch_count):
        pp = wp.vec3(patches[w, region, j, 0], patches[w, region, j, 1], patches[w, region, j, 2])
        nn = wp.vec3(patches[w, region, j, 3], patches[w, region, j, 4], patches[w, region, j, 5])
        if (
            patches[w, region, j, 6] > 0.0
            and wp.length(pp - object_p) <= radius
            and wp.dot(nn, object_n) > 0.25
        ):
            ok = True
    if ok:
        wp.atomic_add(matched, w, index, channel, load)
