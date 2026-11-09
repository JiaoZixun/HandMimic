"""Substep resolved object wrenches, SI units, world frame, torques about COM.

Group order is thumb/index/middle/ring/pinky/palm/table. Positive J is the
impulse ON the object. Opposed labels require loaded sides in the SAME substep.
"""

import numpy as np
import torch
import mujoco
import warp as wp
from mujoco_warp._src.support import contact_force_fn

GROUPS = ("thumb", "index", "middle", "ring", "pinky", "palm", "table")
GROUP_COUNT = 7


def geom_fingers(model):
    out = np.full(model.ngeom, -1, np.int32)
    for g in range(model.ngeom):
        name = model.body(int(model.geom_bodyid[g])).name
        if name == "object":
            out[g] = 6
        elif model.geom(g).name == "table":
            out[g] = 7
        elif name in ("base", "hand_base_link"):
            out[g] = 5
        else:
            for i, f in enumerate(GROUPS[:5]):
                if name.startswith(f):
                    out[g] = i
    return out


def _point_velocity(model, data, body, pos):
    cv = data.cvel[body]
    return cv[3:] + np.cross(cv[:3], pos - data.subtree_com[model.body_rootid[body]])


class ContactReader:
    def __init__(self, env):
        self.env = env
        self.kind = geom_fingers(env.model)
        self.sub = torch.zeros(env.n, 7, 10, device=env.device)
        self.extra = torch.zeros(env.n, 2, device=env.device)
        if env.backend == "warp":
            self.kinds = wp.array(self.kind, dtype=wp.int32, device=str(env.device))
            self.geom_body = wp.array(
                env.model.geom_bodyid.astype(np.int32), dtype=wp.int32, device=str(env.device)
            )
            self.root_body = wp.array(
                env.model.body_rootid.astype(np.int32), dtype=wp.int32, device=str(env.device)
            )
            self.out = wp.from_torch(self.sub, dtype=wp.float32)
            self.extra_out = wp.from_torch(self.extra, dtype=wp.float32)
        self.clear()

    def clear(self):
        if not hasattr(self, "total"):
            self.total = torch.zeros_like(self.sub)
            self.peak = torch.zeros_like(self.sub[..., 0])
            self.fraction = torch.zeros_like(self.peak)
            self.opposed = torch.zeros(self.env.n, device=self.env.device)
            self.hand_table = torch.zeros_like(self.opposed)
            self.penetration = torch.zeros_like(self.opposed)
        for name in ("total", "peak", "fraction", "opposed", "hand_table", "penetration"):
            getattr(self, name).zero_()
        self.steps = 0

    def collect(self):
        if self.env.backend == "warp":
            self.out.zero_()
            self.extra_out.zero_()
        else:
            self.sub.zero_()
            self.extra.zero_()
        if self.env.backend == "native":
            for i, d in enumerate(self.env.datas):
                for ci, c in enumerate(d.contact[: d.ncon]):
                    a, b = self.kind[c.geom1], self.kind[c.geom2]
                    wrench = np.zeros(6)
                    mujoco.mj_contactForce(self.env.model, d, ci, wrench)
                    force = c.frame.reshape(3, 3).T @ wrench[:3]
                    torque = c.frame.reshape(3, 3).T @ wrench[3:]
                    normal = max(0.0, wrench[0])
                    if (a == 7 and 0 <= b < 6) or (b == 7 and 0 <= a < 6):
                        self.extra[i, 0] += normal
                    if a != 6 and b != 6:
                        continue
                    other = b if a == 6 else a
                    group = 6 if other == 7 else other
                    if not 0 <= group < 7:
                        continue
                    sign = -1 if a == 6 else 1
                    force, torque = sign * force, sign * torque
                    torque += np.cross(c.pos - d.xipos[self.env.obj], force)
                    ba, bb = (
                        self.env.model.geom_bodyid[c.geom1],
                        self.env.model.geom_bodyid[c.geom2],
                    )
                    relative = _point_velocity(self.env.model, d, ba, c.pos) - _point_velocity(
                        self.env.model, d, bb, c.pos
                    )
                    normal_axis = c.frame.reshape(3, 3)[0]
                    tangent = relative - normal_axis * np.dot(relative, normal_axis)
                    self.sub[i, group] += torch.tensor(
                        np.r_[
                            normal,
                            force,
                            torque,
                            normal * np.linalg.norm(tangent),
                            normal * max(0.0, np.dot(relative, normal_axis)),
                            0.0,
                        ],
                        device=self.env.device,
                        dtype=torch.float32,
                    )
                    self.extra[i, 1] = max(float(self.extra[i, 1]), max(0.0, -c.dist))
        else:
            d = self.env.sim.wp_data
            wp.launch(
                _collect,
                dim=d.naconmax,
                inputs=[
                    d.nacon,
                    d.contact.worldid,
                    d.contact.geom,
                    d.contact.dist,
                    d.contact.pos,
                    d.contact.frame,
                    d.contact.friction,
                    d.contact.dim,
                    d.contact.efc_address,
                    d.efc.force,
                    d.njmax,
                    int(self.env.model.opt.cone),
                    self.kinds,
                    self.geom_body,
                    self.root_body,
                    d.cvel,
                    d.subtree_com,
                    d.xipos,
                    self.env.obj,
                    self.out,
                    self.extra_out,
                ],
                device=str(self.env.device),
            )
        if self.env.backend == "warp":
            wp.launch(_reduce, dim=self.env.n,
                      inputs=[self.out, self.extra_out, wp.from_torch(self.total),
                              wp.from_torch(self.peak), wp.from_torch(self.fraction),
                              wp.from_torch(self.opposed), wp.from_torch(self.hand_table),
                              wp.from_torch(self.penetration),
                              float(self.env.model.body_mass[self.env.obj]) * 9.81 * 0.02],
                      device=str(self.env.device))
            self.steps += 1
            return
        self.total += self.sub
        self.peak = torch.maximum(self.peak, self.sub[..., 0])
        loaded = self.sub[..., 0] > float(self.env.model.body_mass[self.env.obj]) * 9.81 * 0.02
        self.fraction += loaded.float()
        self.opposed += (loaded[:, 0] & loaded[:, 1:5].any(-1)).float()
        self.hand_table += self.extra[:, 0]
        self.penetration = torch.maximum(self.penetration, self.extra[:, 1])
        self.steps += 1

    def read(self):
        n = max(1, self.steps)
        load = self.total[..., 0] / n
        impulse = self.total[..., 1:4] * (self.env.dt / self.env.substeps)
        angular = self.total[..., 4:7] * (self.env.dt / self.env.substeps)
        return dict(
            contacts=self.fraction / n,
            normal_load=load,
            peak_load=self.peak,
            impulse=impulse,
            angular_impulse=angular,
            slip=self.total[..., 7] / self.total[..., 0].clamp_min(1e-6),
            normal_speed=self.total[..., 8] / self.total[..., 0].clamp_min(1e-6),
            opposed=self.opposed / n,
            hand_table=self.hand_table / n,
            penetration=self.penetration,
            weight=torch.full(
                (self.env.n,),
                float(self.env.model.body_mass[self.env.obj]) * 9.81,
                device=self.env.device,
            ),
        )


@wp.kernel
def _reduce(sub: wp.array3d(dtype=wp.float32), extra: wp.array2d(dtype=wp.float32),
            total: wp.array3d(dtype=wp.float32), peak: wp.array2d(dtype=wp.float32),
            fraction: wp.array2d(dtype=wp.float32), opposed: wp.array(dtype=wp.float32),
            hand_table: wp.array(dtype=wp.float32), penetration: wp.array(dtype=wp.float32),
            threshold: float):
    w = wp.tid()
    other = False
    for g in range(7):
        for k in range(10):
            total[w, g, k] = total[w, g, k] + sub[w, g, k]
        load = sub[w, g, 0]
        peak[w, g] = wp.max(peak[w, g], load)
        if load > threshold:
            fraction[w, g] = fraction[w, g] + 1.0
            if g >= 1 and g < 5:
                other = True
    if sub[w, 0, 0] > threshold and other:
        opposed[w] = opposed[w] + 1.0
    hand_table[w] = hand_table[w] + extra[w, 0]
    penetration[w] = wp.max(penetration[w], extra[w, 1])


@wp.func
def _velocity(cv: wp.spatial_vector, point: wp.vec3, root_com: wp.vec3):
    return wp.spatial_bottom(cv) + wp.cross(wp.spatial_top(cv), point - root_com)


@wp.kernel
def _collect(
    n: wp.array(dtype=wp.int32),
    world: wp.array(dtype=wp.int32),
    geom: wp.array(dtype=wp.vec2i),
    dist: wp.array(dtype=wp.float32),
    pos: wp.array(dtype=wp.vec3),
    frame: wp.array(dtype=wp.mat33),
    friction: wp.array(dtype=wp.types.vector(length=5, dtype=wp.float32)),
    dim: wp.array(dtype=wp.int32),
    adr: wp.array2d(dtype=wp.int32),
    efc: wp.array2d(dtype=wp.float32),
    njmax: int,
    cone: int,
    kind: wp.array(dtype=wp.int32),
    bodies: wp.array(dtype=wp.int32),
    roots: wp.array(dtype=wp.int32),
    cvel: wp.array2d(dtype=wp.spatial_vector),
    subtree: wp.array2d(dtype=wp.vec3),
    xipos: wp.array2d(dtype=wp.vec3),
    obj: int,
    out: wp.array3d(dtype=wp.float32),
    extra: wp.array2d(dtype=wp.float32),
):
    i = wp.tid()
    if i >= n[0]:
        return
    g = geom[i]
    if g[0] < 0 or g[1] < 0:
        return
    a, b, w = kind[g[0]], kind[g[1]], world[i]
    if a != 6 and b != 6 and a != 7 and b != 7:
        return
    f = contact_force_fn(cone, frame, friction, dim, adr, efc, njmax, n, w, i, False)
    normal = wp.max(0.0, f[0])
    if (a == 7 and b >= 0 and b < 6) or (b == 7 and a >= 0 and a < 6):
        wp.atomic_add(extra, w, 0, normal)
    if a != 6 and b != 6:
        return
    other = a
    sign = 1.0
    if a == 6:
        other = b
        sign = -1.0
    group = other
    if other == 7:
        group = 6
    if group < 0 or group > 6:
        return
    fw = (wp.spatial_top(f) @ frame[i]) * sign
    tw = (wp.spatial_bottom(f) @ frame[i]) * sign + wp.cross(pos[i] - xipos[w, obj], fw)
    ba, bb = bodies[g[0]], bodies[g[1]]
    rel = _velocity(cvel[w, ba], pos[i], subtree[w, roots[ba]]) - _velocity(
        cvel[w, bb], pos[i], subtree[w, roots[bb]]
    )
    axis = wp.vec3(frame[i][0, 0], frame[i][0, 1], frame[i][0, 2])
    slip = wp.length(rel - axis * wp.dot(rel, axis))
    wp.atomic_add(out, w, group, 0, normal)
    for j in range(3):
        wp.atomic_add(out, w, group, 1 + j, fw[j])
        wp.atomic_add(out, w, group, 4 + j, tw[j])
    wp.atomic_add(out, w, group, 7, normal * slip)
    wp.atomic_add(out, w, group, 8, normal * wp.max(0.0, wp.dot(rel, axis)))
    wp.atomic_max(extra, w, 1, wp.max(0.0, -dist[i]))
