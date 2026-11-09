"""Table A.1/A.2/A.4 and public-reproduction integration, with Inspire dimensions.

Adapted from the MIT public reproduction at the commit recorded in __init__.py.
No contact, object, residual-action, success bonus, or custom failure cost heads.
"""

import torch
from torch import nn
from ..rotations import apply, conj, exp, log, mul, normalize, rot6d
from ..robot import InspireKinematics, JOINT_NAMES

NJ, STATE_DIM, ACTION_DIM, XI_DIM = 12, 37, 12, 16
# Six virtual wrist coordinates augment the physical finger joint proprioception.
OBS_SIZES = (18, 18, 3, 3, 12)
OBS_DIM = sum(OBS_SIZES)
GOAL_SIZES = (18, 18, 3, 3, 3, 1)
GOAL_DIM = sum(GOAL_SIZES)
WRIST_Q0 = (0.0, 0.0, 0.25, 0.0, 0.0, 0.0)
JOINT_Q0 = (0.0, 0.0, 0.0, 0.0, 0.0, -0.04545, 0.0, -0.04545, 0.0, -0.04545, 0.0, -0.04545)
# BeyondMimic/G1 rule alpha=.25*effort/kp applied to the Inspire/wrist PD gains.
ACTION_SCALE = (
    0.0375,
    0.0375,
    0.0375,
    0.05,
    0.05,
    0.05,
    0.03125,
    0.03125,
    0.03125,
    0.03125,
    0.03125,
    0.03125,
)


def tensor(values, like):
    return torch.as_tensor(values, device=like.device, dtype=like.dtype)


def heading(q):
    w, x, y, z = normalize(q).unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    zeros = torch.zeros_like(yaw)
    return exp(torch.stack((zeros, zeros, yaw), -1))


def gravity(q):
    return apply(conj(q), tensor((0.0, 0.0, -1.0), q).expand(*q.shape[:-1], 3))


def split(s):
    return s[..., :3], s[..., 3:7], s[..., 7:19], s[..., 19:22], s[..., 22:25], s[..., 25:37]


def wrist_coordinates(s):
    return torch.cat((s[..., :3], log(s[..., 3:7])), -1)


def observation(s, prev, xi, noise=False):
    p, q, j, v, w, jd = split(s)
    # The wrist has an external six-DoF actuator: its generalized coordinates/rates
    # must be observable, as actuated humanoid joint coordinates are in Table A.1.
    jq = torch.cat(
        (wrist_coordinates(s) - tensor(WRIST_Q0, s), j - tensor(JOINT_Q0, s) + xi[..., 1:13]), -1
    )
    # Rotvec coordinate rates differ from body angular velocity away from zero;
    # the virtual rotational encoder uses body angular velocity explicitly.
    jv = torch.cat((v, w, jd), -1)
    o = torch.cat((jq, jv, w, gravity(q), prev), -1)
    if noise:
        # No position encoder noise on Cartesian wrist; rotational encoder .01 rad.
        half = tensor([0.0] * 3 + [0.01] * 15 + [0.5] * 18 + [0.2] * 3 + [0.05] * 3 + [0.0] * 12, s)
        o = o + (2 * torch.rand_like(o) - 1) * half
    return o


def flatten_history(hist):
    # (... batch represented as [T,N,D]), mjlab term-major history oldest->newest.
    chunks, start = [], 0
    for d in OBS_SIZES:
        chunks.append(hist[..., start : start + d].permute(1, 0, 2).flatten(1))
        start += d
    return torch.cat(chunks, -1)


def goal_features(s):
    p, q, j, v, w, jd = split(s)
    return torch.cat(
        (
            wrist_coordinates(s) - tensor(WRIST_Q0, s),
            j - tensor(JOINT_Q0, s),
            v,
            w,
            jd,
            gravity(q),
            w,
            apply(conj(heading(q)), v),
            p[..., 2:3],
        ),
        -1,
    )


class Kinematics:
    """URDF FK and exact link-origin spatial velocities, differentiable in all 12 joints."""

    def __init__(self):
        self.robot = InspireKinematics()
        self.names = ("base",) + tuple(j.child for j in self.robot.joints)
        self.joint_idx = {n: i for i, n in enumerate(JOINT_NAMES)}
        self.constants = {}
        limits = {j.name: (j.lower, j.upper) for j in self.robot.joints}
        self.limits = torch.tensor([limits[n] for n in JOINT_NAMES])

    def __call__(self, s):
        p, q, j, v, w, jd = split(s)
        key = (s.device, s.dtype)
        if key not in self.constants:
            self.constants[key] = [
                (tensor(x.xyz, s), tensor(x.quat, s), tensor(x.axis, s)) for x in self.robot.joints
            ]
        poses = {"base": (p, normalize(q), v, apply(q, w))}
        for joint, (offset, rotation, axis) in zip(self.robot.joints, self.constants[key]):
            pp, pq, pv, pw = poses[joint.parent]
            offset_w = apply(pq, offset.expand_as(pp))
            cp = pp + offset_w
            cq = mul(pq, rotation.expand_as(pq))
            cv = pv + torch.linalg.cross(pw, offset_w)
            cw = pw
            if joint.kind == "revolute":
                i = self.joint_idx[joint.name]
                axis_w = apply(cq, axis.expand_as(pp))
                cw = pw + axis_w * jd[..., i : i + 1]
                cq = mul(cq, exp(axis * j[..., i : i + 1]))
            poses[joint.child] = (cp, normalize(cq), cv, cw)
        return tuple(torch.stack([poses[n][i] for n in self.names], -2) for i in range(4))


def termination_features(s, ref):
    return torch.stack(
        (ref[..., 2] - s[..., 2], gravity(ref[..., 3:7])[..., 2] - gravity(s[..., 3:7])[..., 2]), -1
    )


def terminated(s, ref):
    e = termination_features(s, ref).abs()
    return (e[..., 0] > 0.25) | (e[..., 1] > 0.8)


def reward(s, action, prev, ref, fk, *ref_body_values):
    """Eight terms only, exactly Table A.2, dt .02; all physical joints soft limits .9."""
    p, q, v, w = fk(s)
    if len(ref_body_values) == 1:
        rp, rq, rv, rw = ref_body_values[0]
    elif len(ref_body_values) == 4:
        rp, rq, rv, rw = ref_body_values
    else:
        rp, rq, rv, rw = fk(ref)
    # BeyondMimic reanchor: reference z/roll/pitch, robot xy/yaw. Base is anchor.
    yaw = heading(mul(q[..., 0, :], conj(rq[..., 0, :])))
    yb = yaw[..., None, :].expand_as(rq)
    anchor = torch.cat((p[..., 0, :2], rp[..., 0, 2:3]), -1)
    relp = anchor[..., None, :] + apply(yb, rp - rp[..., :1, :])
    relq = mul(yb, rq)

    def sqrot(a, b):
        return log(mul(a, conj(b))).square().sum(-1)

    limits = fk.limits.to(s)
    mid, half = limits.mean(-1), 0.45 * (limits[:, 1] - limits[:, 0])
    violation = (mid - half - s[..., 7:19]).clamp_min(0) + (s[..., 7:19] - mid - half).clamp_min(0)
    terms = {
        "body_position": torch.exp(-(relp - p).square().sum(-1).mean(-1) / 0.3**2),
        "body_orientation": torch.exp(-sqrot(relq, q).mean(-1) / 0.4**2),
        "body_linear_velocity": torch.exp(-(rv - v).square().sum(-1).mean(-1)),
        "body_angular_velocity": torch.exp(-(rw - w).square().sum(-1).mean(-1) / 3.14**2),
        "root_position": 0.5 * torch.exp(-(ref[..., :3] - s[..., :3]).square().sum(-1) / 0.3**2),
        "root_orientation": 0.5 * torch.exp(-sqrot(ref[..., 3:7], s[..., 3:7]) / 0.4**2),
        "action_rate": -0.1 * (action - prev).square().sum(-1),
        "joint_limit": -2 * violation.sum(-1),
    }
    return {k: 0.02 * v for k, v in terms.items()}


class MLP(nn.Module):
    def __init__(self, inp, hidden, out, zero=False, gain=None):
        super().__init__()
        layers = []
        for h in hidden:
            layers += [nn.Linear(inp, h), nn.SiLU()]
            inp = h
        last = nn.Linear(inp, out)
        if zero:
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        elif gain is not None:
            nn.init.orthogonal_(last.weight, gain=gain)
            nn.init.zeros_(last.bias)
        self.net = nn.Sequential(*layers, last)

    def forward(self, x):
        return self.net(x)


def normalize_xi(xi):
    return (xi - tensor((0.75,) + (0.0,) * 15, xi)) / tensor(
        (0.45,) + (0.01,) * 12 + (0.05,) * 3, xi
    )


def state_features(s):
    # Full root position/orientation retained: wrist absolute setpoints use the
    # calibrated world frame, unlike the unactuated G1 floating base.
    p, q, j, v, w, jd = split(s)
    return torch.cat((p, rot6d(q), v, w / 2, j, jd / 5), -1)  # 39 features


def integrate(s, delta):
    dv, dw, djd, dp, dr, dj = delta.split((3, 3, 12, 3, 3, 12), -1)
    p, q, j, v, w, jd = split(s)
    h = heading(q)
    vn, wn, jdn = v + apply(h, 0.3 * dv), w + 0.5 * dw, jd + 2 * djd
    return torch.cat(
        (
            p + 0.02 * vn + apply(h, 0.01 * dp),
            normalize(mul(q, exp(0.02 * wn + 0.02 * dr))),
            j + 0.02 * jdn + 0.02 * dj,
            vn,
            wn,
            jdn,
        ),
        -1,
    )


def state_error(pred, true):
    p, q, j, v, w, jd = split(pred)
    tp, tq, tj, tv, tw, tjd = split(true)
    return torch.cat(
        (
            (p - tp) / 0.05,
            log(mul(conj(tq), q)) / 0.1,
            (v - tv) / 0.5,
            w - tw,
            (j - tj) / 0.1,
            (jd - tjd) / 2,
        ),
        -1,
    )


class WorldModel(nn.Module):
    def __init__(self, hidden=(2048, 2048, 2048)):
        super().__init__()
        self.dynamics = MLP(39 + ACTION_DIM + XI_DIM, hidden, 36, zero=True)
        self.term = MLP(4, (64, 64), 1)

    def forward(self, s, a, xi):
        d = self.dynamics(torch.cat((state_features(s), a, normalize_xi(xi)), -1))
        return integrate(s, d)

    def termination_logits(self, s, ref):
        e = termination_features(s, ref) / tensor((0.25, 0.8), s)
        return self.term(torch.cat((e, e.abs()), -1)).squeeze(-1)


class Policy(nn.Module):
    def __init__(self, history=10, future=10, hidden=(2048, 1024, 512, 256)):
        super().__init__()
        self.encoder = MLP(GOAL_DIM * future, hidden, 32)
        self.decoder = MLP(32 + OBS_DIM * history, hidden, ACTION_DIM, gain=0.01)
        self.register_buffer(
            "obs_scale",
            torch.cat(
                [
                    torch.full((d * history,), 1 / v)
                    for d, v in zip(OBS_SIZES, (1.0, 5.0, 2.0, 1.0, 1.0))
                ]
            ),
        )
        self.register_buffer(
            "goal_scale",
            torch.cat(
                [
                    torch.full((d,), 1 / v)
                    for d, v in zip(GOAL_SIZES, (1.0, 5.0, 1.0, 2.0, 1.0, 1.0))
                ]
            ).repeat(future),
        )

    def forward(self, history, goal):
        z = torch.tanh(self.encoder(goal * self.goal_scale))
        return self.decoder(torch.cat((z, history * self.obs_scale), -1))


class Critic(nn.Module):
    def __init__(self, future=10):
        super().__init__()
        self.mlp = MLP(39 + GOAL_DIM * future + XI_DIM, (256, 128), 1)
        self.register_buffer(
            "goal_scale",
            torch.cat(
                [
                    torch.full((d,), 1 / v)
                    for d, v in zip(GOAL_SIZES, (1.0, 5.0, 1.0, 2.0, 1.0, 1.0))
                ]
            ).repeat(future),
        )

    def forward(self, s, goal, xi):
        return self.mlp(
            torch.cat((state_features(s), goal * self.goal_scale, normalize_xi(xi)), -1)
        ).squeeze(-1)
