"""Versioned hand-object state. State/control have SI units and wxyz quaternions."""

import torch
from ..rotations import exp, mul, conj, log, normalize, apply, rot6d
from ..robot import DRIVE_INDICES, InspireKinematics, JOINT_NAMES

STATE_DIM, ACTION_DIM, CONTEXT_DIM, GEOMETRY_DIM = 75, 12, 12, 192
WP, WQ, Q, WV, WW, QD = (
    slice(0, 3),
    slice(3, 7),
    slice(7, 19),
    slice(19, 22),
    slice(22, 25),
    slice(25, 37),
)
OP, OQ, OV, OW = slice(37, 40), slice(40, 44), slice(44, 47), slice(47, 50)
TP, TQ, TJ, PA = slice(50, 53), slice(53, 57), slice(57, 63), slice(63, 75)
DRIVES = torch.tensor(DRIVE_INDICES)


def initial_state(n, device="cpu"):
    s = torch.zeros(n, STATE_DIM, device=device)
    s[:, WQ.start] = 1.0
    s[:, OQ.start] = 1.0
    s[:, TQ.start] = 1.0
    s[:, WP] = torch.tensor([0.0, 0.0, 0.25], device=device)
    s[:, TP] = s[:, WP]
    fk = InspireKinematics()
    expanded = fk.expand(torch.zeros(n, 6, device=device))
    s[:, Q] = torch.stack([expanded[name] for name in JOINT_NAMES], -1)
    return s


def action_targets(s, action):
    """12 bounded controls -> finite wrist increments, absolute six finger targets."""
    a = action.clamp(-1, 1)
    p = s[..., TP] + a[..., :3] * 0.01
    # Bound target drift from actual wrist to prevent integrator windup.
    p = s[..., WP] + (p - s[..., WP]).clamp(-0.05, 0.05)
    q = normalize(mul(s[..., TQ], exp(a[..., 3:6] * 0.08)))
    lower = torch.zeros(6, device=s.device, dtype=s.dtype)
    upper = torch.tensor([1.308, 0.5997, 1.47, 1.47, 1.47, 1.47], device=s.device, dtype=s.dtype)
    j = lower + (a[..., 6:12] + 1) * 0.5 * (upper - lower)
    return p, q, j


def update_memory(s, a):
    p, q, j = action_targets(s, a)
    return torch.cat((s[..., :50], p, q, j, a.clamp(-1, 1)), -1)


def features(s):
    """Translation-invariant features; world orientation preserves world-control semantics."""
    qi = conj(s[..., WQ])
    gravity = apply(
        qi, torch.tensor([0.0, 0.0, -1.0], device=s.device, dtype=s.dtype).expand_as(s[..., WP])
    )
    return torch.cat(
        (
            s[..., WP][..., 2:3],
            gravity,
            rot6d(s[..., WQ]),
            s[..., Q],
            apply(qi, s[..., WV]),
            s[..., WW],
            s[..., QD],
            apply(qi, s[..., OP] - s[..., WP]),
            rot6d(mul(qi, s[..., OQ])),
            apply(qi, s[..., OV]),
            s[..., OW],
            apply(qi, s[..., TP] - s[..., WP]),
            rot6d(mul(qi, s[..., TQ])),
            s[..., TJ],
            s[..., PA],
        ),
        -1,
    )


FEATURE_DIM = 82


def integrate(s, delta, action, dt=0.02):
    """Learn velocity increments and pose corrections; actuator memory is exact."""
    # delta: dv wrist, dw wrist, dqdot(12), dv object, dw object,
    #        dp wrist, dtheta wrist, dq(12), dp object, dtheta object = 48
    dvw, dww, dqd, dvo, dwo, dpw, drw, dq, dpo, dro = torch.split(
        delta, (3, 3, 12, 3, 3, 3, 3, 12, 3, 3), -1
    )
    wv = s[..., WV] + dvw * 0.2
    ww = s[..., WW] + dww * 0.5
    qd = s[..., QD] + dqd * 2
    ov = s[..., OV] + dvo * 0.2
    ow = s[..., OW] + dwo * 0.5
    wp = s[..., WP] + dt * wv + dpw * 0.005
    wq = normalize(mul(s[..., WQ], exp(dt * ww + drw * 0.02)))
    joints = s[..., Q] + dt * qd + dq * 0.02
    op = s[..., OP] + dt * ov + dpo * 0.005
    oq = normalize(mul(s[..., OQ], exp(dt * ow + dro * 0.02)))
    result = torch.cat((wp, wq, joints, wv, ww, qd, op, oq, ov, ow, s[..., 50:]), -1)
    p, q, j = action_targets(s, action)
    return torch.cat((result[..., :50], p, q, j, action.clamp(-1, 1)), -1)


DELTA_DIM = 48


def error(pred, true):
    scales = [
        (pred[..., WP] - true[..., WP]) / 0.02,
        log(mul(conj(true[..., WQ]), pred[..., WQ])) / 0.1,
        (pred[..., Q] - true[..., Q]) / 0.1,
        (pred[..., WV] - true[..., WV]) / 0.5,
        (pred[..., WW] - true[..., WW]) / 2,
        (pred[..., QD] - true[..., QD]) / 2,
        (pred[..., OP] - true[..., OP]) / 0.02,
        log(mul(conj(true[..., OQ]), pred[..., OQ])) / 0.1,
        (pred[..., OV] - true[..., OV]) / 0.5,
        (pred[..., OW] - true[..., OW]) / 2,
    ]
    return torch.cat(scales, -1)
