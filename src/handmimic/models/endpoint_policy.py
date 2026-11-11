"""Morphology-independent endpoint policy and morphology-specific qpos adapters."""

from torch import nn
import torch
import torch.nn.functional as F

from .world_model import mlp
from ..models import state as st
from ..robot import JOINT_NAMES, InspireKinematics
from ..rotations import apply, conj, exp, log, mul, normalize, rot6d

ENDPOINT_DIM = 24  # five fingertip positions + palm position + palm 6D orientation
INTENT_DIM = 40  # five anchors, five normals, five radii and five confidence values
ENDPOINT_GOAL_DIM = 15 + INTENT_DIM
ENDPOINT_OBS_DIM = ENDPOINT_DIM + 12 + 19
ADAPTER_OUTPUT_DIM = 15  # wrist position, wrist rotation 6D, six drive targets

DRIVE_LOWER = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
DRIVE_UPPER = (1.308, 0.5997, 1.47, 1.47, 1.47, 1.47)


def _rotation_from_6d(value):
    value = value.reshape(*value.shape[:-1], 3, 2)
    first = value[..., 0]
    first = torch.where(first.norm(dim=-1, keepdim=True) < 1e-6, first.new_tensor((1, 0, 0)), first)
    x = F.normalize(first, dim=-1, eps=1e-6)
    y0 = value[..., 1] - (value[..., 1] * x).sum(-1, keepdim=True) * x
    fallback = F.one_hot(x.abs().argmin(-1), num_classes=3).to(x.dtype)
    y0 = torch.where((y0.norm(dim=-1, keepdim=True) < 1e-5), fallback, y0)
    y = F.normalize(y0 - (y0 * x).sum(-1, keepdim=True) * x, dim=-1, eps=1e-6)
    z = F.normalize(torch.linalg.cross(x, y), dim=-1, eps=1e-6)
    return torch.stack((x, y, z), -1)


def _quaternion_from_matrix(matrix):
    """Select the best-conditioned quaternion branch, preserving identity gradients."""
    m00, m01, m02 = matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 0, 2]
    m10, m11, m12 = matrix[..., 1, 0], matrix[..., 1, 1], matrix[..., 1, 2]
    m20, m21, m22 = matrix[..., 2, 0], matrix[..., 2, 1], matrix[..., 2, 2]
    magnitude = torch.sqrt(
        torch.stack(
            (
                1 + m00 + m11 + m22,
                1 + m00 - m11 - m22,
                1 - m00 + m11 - m22,
                1 - m00 - m11 + m22,
            ),
            -1,
        ).clamp_min(1e-8)
    )
    candidates = torch.stack(
        (
            torch.stack((magnitude[..., 0].square(), m21 - m12, m02 - m20, m10 - m01), -1),
            torch.stack((m21 - m12, magnitude[..., 1].square(), m10 + m01, m02 + m20), -1),
            torch.stack((m02 - m20, m10 + m01, magnitude[..., 2].square(), m12 + m21), -1),
            torch.stack((m10 - m01, m20 + m02, m21 + m12, magnitude[..., 3].square()), -1),
        ),
        -2,
    ) / (2 * magnitude[..., :, None])
    index = magnitude.argmax(-1)[..., None, None].expand(*magnitude.shape[:-1], 1, 4)
    return normalize(candidates.gather(-2, index).squeeze(-2))


def endpoint_observation(state, fk=None, task=None):
    """Endpoint-first observation; no joint coordinate enters the shared actor history."""
    fk = InspireKinematics() if fk is None else fk
    poses = fk.link_poses(state[..., st.WP], state[..., st.WQ], state[..., st.Q])
    tips = torch.stack(
        [poses[f"{name}_tip"][0] for name in ("thumb", "index", "middle", "ring", "pinky")], -2
    )
    palm_p, palm_q = fk.palm_pose(state[..., st.WP], state[..., st.WQ], state[..., st.Q])
    inv = conj(state[..., st.OQ])
    tips = apply(inv[..., None, :].expand(*tips.shape[:-1], 4), tips - state[..., None, st.OP])
    palm_p = apply(inv, palm_p - state[..., st.OP])
    palm_q = mul(inv, palm_q)
    endpoints = torch.cat((tips.flatten(-2), palm_p, rot6d(palm_q)), -1)
    object_motion = torch.cat(
        (
            apply(inv, state[..., st.OV]),
            state[..., st.OW],
            rot6d(state[..., st.OQ]),
        ),
        -1,
    )
    if task is None:
        task_features = state.new_zeros(*state.shape[:-1], 19)
    else:
        task_features = task[..., 7:26]
    return torch.cat((endpoints, object_motion, task_features), -1)


def targets_to_action(state, targets):
    """Encode explicit qpos/PD targets as the 12-value actuator memory used by the WM."""
    dp = ((targets[..., :3] - state[..., st.WP]) / 0.01).clamp(-1, 1)
    dq = log(mul(conj(state[..., st.WQ]), targets[..., 3:7]))
    dr = (dq / 0.08).clamp(-1, 1)
    lower = state.new_tensor(DRIVE_LOWER)
    upper = state.new_tensor(DRIVE_UPPER)
    fingers = 2 * (targets[..., 7:13] - lower) / (upper - lower) - 1
    return torch.cat((dp, dr, fingers.clamp(-1, 1)), -1)


def smooth_targets(state, targets, alpha=0.2):
    """Bound command acceleration using the exact target memory stored in WM state."""
    position = (1 - alpha) * state[..., st.TP] + alpha * targets[..., :3]
    rotation_delta = log(mul(conj(state[..., st.TQ]), targets[..., 3:7]))
    rotation = normalize(mul(state[..., st.TQ], exp(alpha * rotation_delta)))
    drives = (1 - alpha) * state[..., st.TJ] + alpha * targets[..., 7:13]
    return torch.cat((position, rotation, drives), -1)


class EndpointActor(nn.Module):
    """Shared object-conditioned policy whose action is a 24D set of endpoint targets."""

    def __init__(self, hidden=512, history=3, future=4):
        super().__init__()
        self.history, self.future = history, future
        self.shape = mlp(st.GEOMETRY_DIM, 32, 128, 2)
        self.net = mlp(
            ENDPOINT_OBS_DIM * history + ENDPOINT_GOAL_DIM * future + 32, ENDPOINT_DIM, hidden
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, history, goals, geometry):
        residual = torch.tanh(
            self.net(torch.cat((history.flatten(-2), goals.flatten(-2), self.shape(geometry)), -1))
        )
        intent = goals[:, 0, 15:]
        anchors = intent[:, :15].reshape(-1, 5, 3)
        normals = F.normalize(intent[:, 15:30].reshape(-1, 5, 3), dim=-1, eps=1e-6)
        confidence = intent[:, 35:40].clamp_min(0)
        current_tips = history[:, -1, :15].reshape(-1, 5, 3)
        weights = confidence / confidence.sum(-1, keepdim=True).clamp_min(1e-6)
        center = (weights[..., None] * anchors).sum(-2)
        normal = F.normalize((weights[..., None] * normals).sum(-2), dim=-1, eps=1e-6)
        # Intent guides placement; the actor must still be able to open, search
        # and change grip pressure outside a potentially tiny intersection.
        finger_residual = residual[:, :15].reshape(-1, 5, 3) * 0.12
        fingertips = anchors + finger_residual
        fingertips = torch.where((confidence > 0.05)[..., None], fingertips, current_tips)
        palm = center + normal * 0.10 + residual[:, 15:18] * 0.20
        palm_rotation = _rotation_from_6d(history[:, -1, 18:24] + residual[:, 18:24] * 2)
        palm_rotation = palm_rotation[..., :, :2].reshape(-1, 6)
        return torch.cat((fingertips.flatten(-2), palm, palm_rotation), -1)


class InspireQposAdapter(nn.Module):
    """Small hand-specific inverse-kinematics model mapping endpoints to PD qpos targets."""

    def __init__(self, hidden=128):
        super().__init__()
        self.fk = InspireKinematics()
        self.net = mlp(ENDPOINT_DIM * 2 + 15, ADAPTER_OUTPUT_DIM, hidden, 2)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, state, endpoints):
        current = endpoint_observation(state, self.fk)[..., :ENDPOINT_DIM]
        inv = conj(state[..., st.OQ])
        wrist_p = apply(inv, state[..., st.WP] - state[..., st.OP])
        wrist_q = rot6d(mul(inv, state[..., st.WQ]))
        drive = state[..., st.Q][..., st.DRIVES.to(state.device)]
        features = torch.cat((endpoints, current, wrist_p, wrist_q, drive), -1)
        raw = self.net(features)
        wrist_p_local = 0.4 * torch.tanh(raw[..., :3] / 0.4)
        wrist_rotation_local = _rotation_from_6d(raw[..., 3:9] + raw.new_tensor((1, 0, 0, 1, 0, 0)))
        wrist_q_local = _quaternion_from_matrix(wrist_rotation_local)
        lower, upper = raw.new_tensor(DRIVE_LOWER), raw.new_tensor(DRIVE_UPPER)
        drive_target = lower + (torch.tanh(raw[..., 9:]) + 1) * 0.5 * (upper - lower)
        world_p = state[..., st.OP] + apply(state[..., st.OQ], wrist_p_local)
        world_q = normalize(mul(state[..., st.OQ], wrist_q_local))
        return torch.cat((world_p, world_q, drive_target), -1)


class EndpointPolicy(nn.Module):
    """Actor plus hand-specific adapter. The shared endpoint actor remains separately addressable."""

    def __init__(self, hidden=512, history=3, future=4, adapter_hidden=128):
        super().__init__()
        self.shared = EndpointActor(hidden, history, future)
        self.adapter = InspireQposAdapter(adapter_hidden)

    def forward(self, history, goals, geometry, state):
        endpoints = self.shared(history, goals, geometry)
        targets = smooth_targets(state, self.adapter(state, endpoints))
        action = targets_to_action(state, targets)
        return action, targets, endpoints

    def act(self, history, goals, geometry, state):
        return self.forward(history, goals, geometry, state)

    def freeze_shared(self):
        """Train only this morphology's adapter while retaining endpoint task behavior."""
        self.shared.requires_grad_(False)


class EndpointCritic(nn.Module):
    def __init__(self, hidden=512, history=3, future=4):
        super().__init__()
        self.shape = mlp(st.GEOMETRY_DIM, 32, 128, 2)
        self.net = mlp(ENDPOINT_OBS_DIM * history + ENDPOINT_GOAL_DIM * future + 32, 1, hidden)

    def forward(self, history, goals, geometry):
        value = self.net(
            torch.cat((history.flatten(-2), goals.flatten(-2), self.shape(geometry)), -1)
        )
        return value.squeeze(-1)


def initialize_inspire_adapter(adapter, device, samples=4096, steps=128, seed=1729):
    """Supervise the small inverse map using reachable configurations generated by Inspire FK."""
    generator = torch.Generator(device=device).manual_seed(seed)
    fk = adapter.fk
    base = st.initial_state(samples, device)
    base[:, st.OQ] = exp(torch.randn(samples, 3, device=device, generator=generator))
    base[:, st.WQ] = exp(torch.randn(samples, 3, device=device, generator=generator))
    base[:, st.OP] = torch.randn(samples, 3, device=device, generator=generator) * 0.05
    base[:, st.WP] = (
        base[:, st.OP] + torch.randn(samples, 3, device=device, generator=generator) * 0.15
    )
    current_drive = torch.rand(samples, 6, device=device, generator=generator) * torch.tensor(
        DRIVE_UPPER, device=device
    )
    base[:, st.Q] = torch.stack([fk.expand(current_drive)[name] for name in JOINT_NAMES], -1)
    target = base.clone()
    target[:, st.WQ] = exp(torch.randn(samples, 3, device=device, generator=generator))
    target[:, st.WP] = (
        target[:, st.OP] + torch.randn(samples, 3, device=device, generator=generator) * 0.15
    )
    target_drive = torch.rand(samples, 6, device=device, generator=generator) * torch.tensor(
        DRIVE_UPPER, device=device
    )
    target[:, st.Q] = torch.stack([fk.expand(target_drive)[name] for name in JOINT_NAMES], -1)
    endpoints = endpoint_observation(target, fk)[..., :ENDPOINT_DIM]
    target_qpos = torch.cat((target[:, st.WP], target[:, st.WQ], target_drive), -1)
    optimizer = torch.optim.Adam(adapter.parameters(), lr=1e-3)
    batch = min(512, samples)
    for _ in range(steps):
        ids = torch.randint(samples, (batch,), device=device, generator=generator)
        prediction = adapter(base[ids], endpoints[ids])
        position = F.smooth_l1_loss(
            (prediction[:, :3] - target_qpos[ids, :3]) / 0.1, torch.zeros_like(prediction[:, :3])
        )
        rotation = log(mul(conj(target_qpos[ids, 3:7]), prediction[:, 3:7]))
        orientation = F.smooth_l1_loss(rotation / 0.5, torch.zeros_like(rotation))
        drives = F.smooth_l1_loss(
            (prediction[:, 7:] - target_qpos[ids, 7:]) / prediction.new_tensor(DRIVE_UPPER),
            torch.zeros_like(prediction[:, 7:]),
        )
        loss = position + orientation + drives
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        optimizer.step()
    return float(loss.detach())
