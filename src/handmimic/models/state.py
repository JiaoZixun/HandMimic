"""Versioned hand-object state. State/control have SI units and wxyz quaternions."""

import torch
from ..rotations import exp, mul, conj, log, normalize, apply, rot6d
from ..robot import DRIVE_INDICES, InspireKinematics, JOINT_NAMES

STATE_DIM, ACTION_DIM, CONTEXT_DIM, GEOMETRY_DIM = 75, 12, 20, 384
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


def action_targets(s, action, smooth=False):
    """12 bounded controls -> finite wrist increments, absolute six finger targets."""
    a = action
    if smooth:
        # Convex smoothing bounds wrist velocity and command acceleration.
        wrist = 0.8 * s[..., PA][..., :6] + 0.2 * action[..., :6]
        a = torch.cat((wrist, action[..., 6:]), -1)
    p = s[..., TP] + a[..., :3] * 0.01
    # Bound target drift from actual wrist to prevent integrator windup.
    p = s[..., WP] + 0.05 * torch.tanh((p - s[..., WP]) / 0.05)
    q = normalize(mul(s[..., TQ], exp(a[..., 3:6] * 0.08)))
    lower = torch.zeros(6, device=s.device, dtype=s.dtype)
    upper = torch.tensor([1.308, 0.5997, 1.47, 1.47, 1.47, 1.47], device=s.device, dtype=s.dtype)
    j = lower + (a[..., 6:12] + 1) * 0.5 * (upper - lower)
    return p, q, j


def update_memory(s, a):
    p, q, j = action_targets(s, a)
    return torch.cat((s[..., :50], p, q, j, a), -1)


def targets_tensor(s, action, smooth=False):
    return torch.cat(action_targets(s, action, smooth=smooth), -1)


def with_targets(s, action, targets=None):
    targets = targets_tensor(s, action) if targets is None else targets
    return torch.cat((s[..., :50], targets, action), -1)


def physical_context(model, obj, dt, device="cpu"):
    """SI: mass, body-frame inertia(9), body->COM(3), mu hand/table, g(3), table z, dt."""
    import numpy as np
    import mujoco

    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, model.body_iquat[obj])
    rotation = rotation.reshape(3, 3)
    inertia = rotation @ np.diag(model.body_inertia[obj]) @ rotation.T
    table = model.geom("table").id
    friction = model.geom_friction[table, 0]
    value = np.r_[
        model.body_mass[obj],
        inertia.reshape(-1),
        model.body_ipos[obj],
        friction,
        friction,
        model.opt.gravity,
        model.geom_pos[table, 2] + model.geom_size[table, 2],
        dt,
    ]
    return torch.as_tensor(value, device=device, dtype=torch.float32)


def com_state(s, context):
    """Native free-joint OP/OV are body origin; OW is body-frame angular velocity."""
    offset = apply(s[..., OQ], context[..., 10:13])
    omega = apply(s[..., OQ], s[..., OW])
    return s[..., OP] + offset, s[..., OV] + torch.linalg.cross(omega, offset), omega


def rigid_object(s, context, impulse, angular_impulse, dt, position_fraction=0.55):
    """Integrate WORLD impulses about COM; store body origin and BODY angular speed."""
    from ..rotations import matrix

    cp, cv, omega = com_state(s, context)
    old_velocity = cv
    mass = context[..., :1].clamp_min(1e-5)
    rb = matrix(s[..., OQ])
    inertia_b = context[..., 1:10].reshape(*s.shape[:-1], 3, 3)
    inertia_w = rb @ inertia_b @ rb.transpose(-1, -2)
    momentum = (inertia_w @ omega.unsqueeze(-1)).squeeze(-1) + angular_impulse
    cv = cv + context[..., 15:18] * dt + impulse / mass
    # Fixed point midpoint angular velocity accounts for rotating non-spherical inertia.
    omega_next = torch.linalg.solve(inertia_w, momentum.unsqueeze(-1)).squeeze(-1)
    oq = s[..., OQ]
    for _ in range(2):
        oq = normalize(mul(exp(dt * (omega + omega_next) * 0.5), s[..., OQ]))
        rn = matrix(oq)
        iw = rn @ inertia_b @ rn.transpose(-1, -2)
        omega_next = torch.linalg.solve(iw, momentum.unsqueeze(-1)).squeeze(-1)
    offset = apply(oq, context[..., 10:13])
    # Ten semi-implicit physics substeps give 0.55, rather than a whole control
    # step of post-impulse velocity. This is exact for constant acceleration.
    op = cp + dt * ((1 - position_fraction) * old_velocity + position_fraction * cv) - offset
    ov = cv - torch.linalg.cross(omega_next, offset)
    ow = apply(conj(oq), omega_next)
    return op, oq, ov, ow


HAND_DELTA_DIM = 36


def integrate_hand(s, delta, action, dt=0.02, targets=None):
    dv, dw, dqd, dp, dr, dq = torch.split(delta, (3, 3, 12, 3, 3, 12), -1)
    v, w, qd = s[..., WV] + 0.2 * dv, s[..., WW] + 0.5 * dw, s[..., QD] + 2 * dqd
    physical = torch.cat(
        (
            s[..., WP] + dt * v + 0.005 * dp,
            normalize(mul(s[..., WQ], exp(dt * w + 0.02 * dr))),
            s[..., Q] + dt * qd + 0.02 * dq,
            v,
            w,
            qd,
            s[..., 37:50],
        ),
        -1,
    )
    return with_targets(physical, action, targets)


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
