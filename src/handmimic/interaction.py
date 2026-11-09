"""Differentiable local geometry shared by task memory, controller and joint WM."""

import torch
from .models import state as st
from .robot import InspireKinematics
from .rotations import apply, conj


def smoothstep(x):
    # C1 with exactly zero value/derivative outside the support.
    x = x.clamp(0, 1)
    return x.square() * (3 - 2 * x)


def compact_gate(gap, band=0.018):
    return smoothstep((band - gap) / band)


class InteractionGeometry:
    def __init__(self):
        self.fk = InspireKinematics()
        self.calibration = self.fk.enclosure_calibration()
        self.sdf_grid = self.sdf_bounds = self.sdf_spacing = self.sdf_normals = None

    def configure_sdf(self, path, device="cpu"):
        """Load a once-prepared collision-proxy signed-distance grid and gradient."""
        import numpy as np

        with np.load(path) as data:
            if not bool(data["sdf_sign_valid"]):
                raise ValueError(f"invalid signed-distance cache: {path}")
            sdf = data["sdf"].astype(np.float32)
            bounds = data["bounds"].astype(np.float32)
        spacing = (bounds[1] - bounds[0]) / (np.asarray(sdf.shape) - 1)
        gradients = np.stack(np.gradient(sdf, *spacing, edge_order=1), -1)
        self.sdf_grid = torch.as_tensor(sdf, device=device)
        self.sdf_bounds = torch.as_tensor(bounds, device=device)
        self.sdf_spacing = torch.as_tensor(spacing, device=device)
        self.sdf_normals = torch.nn.functional.normalize(
            torch.as_tensor(gradients, device=device), dim=-1, eps=1e-6
        )

    def _sdf(self, local):
        if self.sdf_grid is None:
            raise RuntimeError("object SDF has not been configured")
        grid = self.sdf_grid.to(local)
        lo, hi = self.sdf_bounds.to(local)
        spacing = self.sdf_spacing.to(local)
        shape = torch.as_tensor(grid.shape, device=local.device, dtype=local.dtype)
        coord = (local - lo) / spacing
        clamped = torch.minimum(coord.clamp_min(0), shape - 1 - 1e-5)
        base = clamped.floor().long()
        frac = clamped - base.to(local.dtype)
        value = torch.zeros(local.shape[:-1], device=local.device, dtype=local.dtype)
        normal = torch.zeros_like(local)
        normals = self.sdf_normals.to(local)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    corner = (base + base.new_tensor([dx, dy, dz])).unbind(-1)
                    weight = (
                        (frac[..., 0] if dx else 1 - frac[..., 0])
                        * (frac[..., 1] if dy else 1 - frac[..., 1])
                        * (frac[..., 2] if dz else 1 - frac[..., 2])
                    )
                    value = value + weight * grid[corner]
                    normal = normal + weight[..., None] * normals[corner]
        outside = torch.relu(lo - local) + torch.relu(local - hi)
        value = value + outside.norm(dim=-1)
        normal = torch.where(
            (outside.norm(dim=-1) > 0)[..., None],
            torch.nn.functional.normalize(outside, dim=-1, eps=1e-6),
            normal,
        )
        return value, torch.nn.functional.normalize(normal, dim=-1, eps=1e-6)

    def enclosure(self, s, object_position=None, object_quaternion=None, geometry=None):
        """Object section in palm space; anchored OP prevents imaginary object chasing."""
        pp, pq = self.fk.palm_pose(s[..., st.WP], s[..., st.WQ], s[..., st.Q])
        op = s[..., st.OP] if object_position is None else object_position
        oq = s[..., st.OQ] if object_quaternion is None else object_quaternion
        center = torch.as_tensor(self.calibration["center"], device=s.device, dtype=s.dtype)
        half = torch.as_tensor(self.calibration["half_extent"], device=s.device, dtype=s.dtype)
        if geometry is None:
            points = op[..., None, :]
        else:
            surface = geometry.reshape(*geometry.shape[:-1], 64, 6)[..., :3]
            points = op[..., None, :] + apply(
                oq[..., None, :].expand(*surface.shape[:-1], 4), surface
            )
        local = apply(
            conj(pq)[..., None, :].expand(*points.shape[:-1], 4), points - pp[..., None, :]
        )
        # Normalized soft section selection works for upright and horizontal objects.
        outside = torch.nn.functional.softplus(((local - center).abs() - half) / 0.008) * 0.008
        distances = outside.square().sum(-1)
        weight = torch.softmax(-distances / 0.0004, -1)
        distance = (weight * distances).sum(-1).add(1e-10).sqrt()
        return 1 / (1 + (distance / 0.045).square()), distance, pp, pq

    def candidates(self, s):
        poses = self.fk.link_poses(s[..., st.WP], s[..., st.WQ], s[..., st.Q])
        tip = torch.stack(
            [poses[f"{f}_tip"][0] for f in ("thumb", "index", "middle", "ring", "pinky")], -2
        )
        mid = torch.stack(
            [poses[f"{f}_intermediate"][0] for f in ("thumb", "index", "middle", "ring", "pinky")],
            -2,
        )
        proximal = torch.stack(
            [poses[f"{f}_proximal"][0] for f in ("thumb", "index", "middle", "ring", "pinky")], -2
        )
        pp, pq = self.fk.palm_pose(s[..., st.WP], s[..., st.WQ], s[..., st.Q])
        # palm closing side from the real collision box, local x is outward.
        pp = pp + apply(pq, pp.new_tensor([-0.016, 0, 0]).expand_as(pp))
        return torch.cat((tip, (tip + mid) * 0.5, (mid + proximal) * 0.5, pp[..., None, :]), -2)

    def local(self, s, geometry):
        points = self.candidates(s)
        if self.sdf_grid is not None:
            local = apply(
                conj(s[..., st.OQ])[..., None, :].expand(*points.shape[:-1], 4),
                points - s[..., None, st.OP],
            )
            signed, normal = self._sdf(local)
            distance = signed.abs()
            gap = signed - 0.006
            gate = compact_gate(distance - 0.006) * compact_gate(gap)
            worldnormal = apply(s[..., st.OQ][..., None, :].expand(*normal.shape[:-1], 4), normal)
            contactpoint = s[..., None, st.OP] + apply(
                s[..., st.OQ][..., None, :].expand(*local.shape[:-1], 4),
                local - normal * signed[..., None],
            )
            return dict(
                points=points,
                position=contactpoint,
                normal=-worldnormal,
                gap=gap,
                gate=gate,
                distance=distance,
            )
        surface = geometry.reshape(*geometry.shape[:-1], 64, 6)
        local = apply(
            conj(s[..., st.OQ])[..., None, :].expand(*points.shape[:-1], 4),
            points - s[..., None, st.OP],
        )
        diff = local[..., :, None, :] - surface[..., None, :, :3]
        d2 = diff.square().sum(-1)
        weights = torch.softmax(-d2 / 0.00008, -1)
        nearest = (weights[..., None] * surface[..., None, :, :3]).sum(-2)
        normals = torch.nn.functional.normalize(
            (weights[..., None] * surface[..., None, :, 3:]).sum(-2), dim=-1, eps=1e-6
        )
        signed = ((local - nearest) * normals).sum(-1)
        # Euclidean broad phase prevents a distant point behind a surface plane
        # from exerting force. The force is exactly zero outside 18 mm.
        distance = (weights * d2).sum(-1).add(1e-12).sqrt()
        gap = signed - 0.006
        gate = compact_gate(distance - 0.006) * compact_gate(gap)
        worldnormal = apply(s[..., st.OQ][..., None, :].expand(*normals.shape[:-1], 4), normals)
        contactpoint = s[..., None, st.OP] + apply(
            s[..., st.OQ][..., None, :].expand(*nearest.shape[:-1], 4), nearest
        )
        return dict(
            points=points,
            position=contactpoint,
            normal=-worldnormal,
            gap=gap,
            gate=gate,
            distance=distance,
        )


TASK_DIM = 11
N, B, TAU, ELAPSED, STABLE = 0, 1, 2, 3, 4
ANCHOR = slice(5, 8)
MODE, KAPPA, STREAK = 8, 9, 10  # hard A/G/C; intent progress; consecutive bearing steps


def initial_task(s, grasp_frame):
    m = s.new_zeros(*s.shape[:-1], TASK_DIM)
    m[..., TAU] = grasp_frame
    m[..., ANCHOR] = s[..., st.OP]
    return m


def stage_weights(m):
    return torch.nn.functional.one_hot(m[..., MODE].detach().long().clamp(0, 2), 3).to(m.dtype)


def policy_features(s, m):
    # Clock/elapsed have bounded scale; anchor is relative rather than world position.
    return torch.cat(
        (
            st.features(s),
            m[..., :2],
            m[..., 2:5] / 100,
            m[..., ANCHOR] - s[..., st.OP],
            m[..., MODE : MODE + 1] / 2,
            m[..., KAPPA : KAPPA + 1],
            m[..., STREAK : STREAK + 1] / 6,
        ),
        -1,
    )


def update_task(
    s,
    m,
    signals,
    geometry,
    grasp_frame,
    end_frame,
    dt=0.02,
    geo=None,
    certify_steps=6,
    lift_clearance=0.012,
    max_slip=0.05,
):
    geo = geo or InteractionGeometry()
    enclosure, *_ = geo.enclosure(s, geometry=geometry)
    from .starts import bearing_certificate

    contact = signals["normal_load"][..., :5].amax(-1) > 0.02 * signals["weight"]
    mode = m[..., MODE].detach()
    mode = torch.where((mode < 0.5) & ((enclosure > 0.6) | contact), 1.0, mode)
    certified = bearing_certificate(signals, lift_clearance, max_slip)
    streak = torch.where(certified, m[..., STREAK] + 1, torch.zeros_like(m[..., STREAK]))
    mode = torch.where((mode == 1) & (streak >= certify_steps), 2.0, mode)
    mode = torch.where((mode == 2) & ~certified, 1.0, mode)
    n = (mode >= 1).to(s.dtype)
    weight = signals["weight"].clamp_min(0.01)
    hand_support = signals["impulse"][..., :6, 2].sum(-1) / (weight * dt)
    unload = 1 - signals["impulse"][..., 6, 2] / (weight * dt)
    clearance = smoothstep((signals["clearance"] - 0.002) / 0.012)
    load = signals["normal_load"][..., :6]
    loaded = load / (load + 0.02 * weight[..., None])
    speed = (signals["slip"][..., :6] * loaded).sum(-1) / loaded.sum(-1).clamp_min(0.01)
    slip = torch.exp(-(speed / 0.08).square())
    support = smoothstep(hand_support / 0.7) * smoothstep(unload / 0.8)
    b = (mode == 2).to(s.dtype)
    # The demonstration clock is frozen throughout G and after any lost grasp.
    rate = b
    tau = m[..., TAU] + rate
    tau = end_frame - (end_frame - tau).clamp_min(0)  # endpoint only, outside normal region
    stable = torch.where(certified, m[..., STABLE] + dt, torch.zeros_like(m[..., STABLE]))
    kappa = torch.maximum(m[..., KAPPA], enclosure)
    return torch.cat(
        (
            n[..., None],
            b[..., None],
            tau[..., None],
            (m[..., ELAPSED] + 1)[..., None],
            stable[..., None],
            m[..., ANCHOR],
            mode[..., None],
            kappa[..., None],
            streak[..., None],
        ),
        -1,
    )
