"""Morphology-independent endpoint policy and morphology-specific qpos adapters."""

from torch import nn
import torch
import torch.nn.functional as F

from .world_model import mlp
from ..models import state as st
from ..robot import JOINT_NAMES, InspireKinematics
from ..rotations import apply, conj, exp, log, matrix, mul, normalize, rot6d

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


APPROACH_STANDOFF = 0.04  # pre-contact clearance along the intent normal while far
NEAR_OUTER, NEAR_INNER = 0.06, 0.015  # edge distance where approach hands over to contact
TIP_STEP, PALM_STEP = 0.03, 0.04  # bounded geometric bias per control step (object frame)
WRIST_STEP = (0.010, 0.003)  # executed wrist target speed far/near: 0.5 / 0.15 m/s
WRIST_TURN = (0.05, 0.03)  # rad per control step far/near
DRIVE_STEP = 0.06  # rad per control step for each drive target
OPEN_DRIVE = 0.15  # far-field drive ceiling as a fraction of the closing range


def _clip_norm(value, limit):
    norm = value.norm(dim=-1, keepdim=True)
    return value * (limit / norm.clamp_min(1e-9)).clamp(max=1)


def intent_edge_distance(tips, intent):
    """Confidence-weighted fingertip distance to the fixed intent-region boundary.

    ``tips`` are object-frame fingertips (..., 5, 3); ``intent`` is the 40D fixed
    region block (anchors, normals, radii, confidence). Returns (distance, per_finger).
    """
    anchors = intent[..., :15].reshape(*intent.shape[:-1], 5, 3)
    radius = intent[..., 30:35]
    confidence = intent[..., 35:40].clamp_min(0) * (intent[..., 35:40] > 0.05)
    edge = (tips - anchors).norm(dim=-1) - radius
    edge = torch.nn.functional.softplus(edge / 0.004) * 0.004
    weights = confidence / confidence.sum(-1, keepdim=True).clamp_min(1e-6)
    return (weights * edge).sum(-1), edge


PALM_OFFSET = 0.08  # palm-centre distance from the weighted intent centre at contact
MIN_UP = 0.45  # approach direction never points below this world-up component


def palm_approach_axis(intent, up=None):
    """Weighted intent centre and outward approach direction in the object frame.

    ``up`` is world +z expressed in the object frame. When given, the direction is
    lifted so the palm never approaches from below the object (through the table).
    """
    anchors = intent[..., :15].reshape(*intent.shape[:-1], 5, 3)
    normals = F.normalize(intent[..., 15:30].reshape(*intent.shape[:-1], 5, 3), dim=-1, eps=1e-6)
    confidence = intent[..., 35:40].clamp_min(0) * (intent[..., 35:40] > 0.05)
    weights = confidence / confidence.sum(-1, keepdim=True).clamp_min(1e-6)
    center = (weights[..., None] * anchors).sum(-2)
    averaged = (weights[..., None] * normals).sum(-2)
    # Opposing regions cancel their normals; fall back to the radial direction.
    radial = F.normalize(center, dim=-1, eps=1e-6)
    direction = torch.where(averaged.norm(dim=-1, keepdim=True) > 0.3,
                            F.normalize(averaged, dim=-1, eps=1e-6), radial)
    if up is not None:
        lift = (MIN_UP - (direction * up).sum(-1, keepdim=True)).clamp_min(0)
        direction = F.normalize(direction + lift * up, dim=-1, eps=1e-6)
    return center, direction


def object_up(history_last):
    """World +z in the object frame from the observed object rotation (6D, cols)."""
    rotation = _rotation_from_6d(history_last[..., 30:36])
    return rotation[..., 2, :]


def approach_gate(history_last, goals):
    """1 inside the contact band, 0 in the far field; shared by Actor, executor and reward.

    Opens only on the confidence-weighted fingertip distance to the intent edge. A
    palm-standoff gate built from averaged intent normals used to open the band at
    a pose on the wrong side of the object (40% of clips disagree with the
    demonstration's approach side by >60 deg) and switched off the reference early.
    """
    intent = goals[:, 0, 15:]
    distance, _ = intent_edge_distance(history_last[..., :15].reshape(-1, 5, 3), intent)
    return near_from_edge(distance), distance


def near_from_edge(distance):
    return smoothstep_local((NEAR_OUTER - distance) / (NEAR_OUTER - NEAR_INNER))


def smoothstep_local(x):
    x = x.clamp(0, 1)
    return x.square() * (3 - 2 * x)


def limit_targets(state, targets, near):
    """Unified execution layer: bound the commanded change from the stored PD target.

    Used by real collection, evaluation, interventions and WM imagination, so an
    approach cannot be faster in imagination than in physics. Near the intent the
    wrist slows down so first contact is low-impact; fingers keep a fixed rate.
    """
    near = near[..., None]
    lin = WRIST_STEP[0] + (WRIST_STEP[1] - WRIST_STEP[0]) * near
    turn = WRIST_TURN[0] + (WRIST_TURN[1] - WRIST_TURN[0]) * near
    position = state[..., st.TP] + _clip_norm(targets[..., :3] - state[..., st.TP], lin)
    delta = log(mul(conj(state[..., st.TQ]), targets[..., 3:7]))
    rotation = normalize(mul(state[..., st.TQ], exp(_clip_norm(delta, turn))))
    drives = state[..., st.TJ] + (targets[..., 7:13] - state[..., st.TJ]).clamp(-DRIVE_STEP, DRIVE_STEP)
    return torch.cat((position, rotation, drives), -1)


def endpoint_probe(state, goals, scale=1.0):
    """Per-step endpoint offsets for a persistent near-field exploration branch.

    Branch types: squeeze (tips into their regions), release (out along normals),
    lift (all endpoints up in the world frame), shear (random tangent). Offsets are
    object-frame metres per control step and are bounded by the execution limiter.
    """
    n = len(state)
    intent = goals[:, 0, 15:]
    normals = F.normalize(intent[:, 15:30].reshape(-1, 5, 3), dim=-1, eps=1e-6)
    up = apply(conj(state[:, st.OQ]), state.new_tensor((0.0, 0.0, 1.0)).expand(n, 3))
    kind = torch.randint(4, (n,), device=state.device)
    magnitude = scale * (0.004 + 0.008 * torch.rand(n, 1, 1, device=state.device))
    tips = torch.zeros(n, 5, 3, device=state.device)
    palm = torch.zeros(n, 3, device=state.device)
    tips = torch.where((kind == 0)[:, None, None], -normals * magnitude, tips)
    tips = torch.where((kind == 1)[:, None, None], normals * magnitude, tips)
    lift = up[:, None, :] * magnitude
    tips = torch.where((kind == 2)[:, None, None], lift - 0.3 * normals * magnitude, tips)
    palm = torch.where((kind == 2)[:, None], lift[:, 0], palm)
    shear = F.normalize(torch.randn(n, 3, device=state.device), dim=-1)[:, None] * magnitude
    tips = torch.where((kind == 3)[:, None, None], shear.expand(-1, 5, -1), tips)
    palm = torch.where((kind == 3)[:, None], shear[:, 0], palm)
    return torch.cat((tips.flatten(-2), palm, state.new_zeros(n, 6)), -1)


# The retargeted reference guides the whole approach up to the demonstration's grasp
# pose and fades out on the same fingertip-edge band that opens the contact gate,
# so its weight is exactly 1 - near: zero inside the band, where the actor alone
# decides the grasp. (v3 faded it at 6-15 cm and handed the last stretch to a
# geometric palm goal on the wrong side of the object.)
REF_ROTATION_STEP = 0.05  # rad per control step toward the reference palm orientation


def reference_guidance(edge):
    """1 far from the intent, 0 inside the contact band; shared by actor and reward."""
    return 1 - near_from_edge(edge)


def reference_nominal(current_tips, current_palm, current_rotation, reference, edge, confidence):
    """Blend the retargeted approach reference into the nominal endpoint, then decay it.

    ``reference`` is an object-frame snapshot of the demonstration hand at the matched
    approach progress: fingertip positions (5, 3), palm position, palm 6D rotation and a
    validity flag. Guidance is a bounded per-step pull toward that snapshot, scaled by
    the edge-distance weight, so it supplies direction without replacing the endpoint
    target or bypassing the execution limiter. Invalid or missing references contribute
    nothing, so deployment does not depend on them.
    """
    tips_ref, palm_ref, rotation_ref, valid = reference
    weight = reference_guidance(edge) * confidence * valid
    tips = current_tips + _clip_norm(tips_ref - current_tips, TIP_STEP) * weight[:, None, None]
    palm_weight = weight
    palm = current_palm + _clip_norm(palm_ref - current_palm, PALM_STEP) * palm_weight[:, None]
    now = _rotation_from_6d(current_rotation)
    target = _rotation_from_6d(rotation_ref)
    delta = log(_quaternion_from_matrix(target @ now.transpose(-1, -2)))
    step = _clip_norm(delta, REF_ROTATION_STEP) * palm_weight[:, None]
    rotation = matrix(exp(step)) @ now
    return tips, palm, rotation[..., :, :2].reshape(-1, 6), weight


class EndpointActor(nn.Module):
    """Shared object-conditioned policy whose action is a 24D set of endpoint targets.

    The nominal endpoint is the *current* endpoint plus a bounded geometric
    approach bias toward a pre-contact pose outside the intent region (standoff
    along its normal). The standoff vanishes inside the contact band, so the
    policy residual decides closing, squeezing and searching. With a zero
    residual the hand therefore approaches and stops at the surface instead of
    being commanded into the object from the first step.
    """

    def __init__(self, hidden=512, history=3, future=4):
        super().__init__()
        self.history, self.future = history, future
        self.shape = mlp(st.GEOMETRY_DIM, 32, 128, 2)
        self.net = mlp(
            ENDPOINT_OBS_DIM * history + ENDPOINT_GOAL_DIM * future + 32, ENDPOINT_DIM, hidden
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def nominal(self, history, goals, reference=None):
        intent = goals[:, 0, 15:]
        anchors = intent[:, :15].reshape(-1, 5, 3)
        normals = F.normalize(intent[:, 15:30].reshape(-1, 5, 3), dim=-1, eps=1e-6)
        valid = intent[:, 35:40] > 0.05
        last = history[:, -1]
        current_tips = last[:, :15].reshape(-1, 5, 3)
        current_palm = last[:, 15:18]
        near, distance = approach_gate(last, goals)
        standoff = APPROACH_STANDOFF * (1 - near)[:, None, None]
        desired = anchors + normals * standoff
        tips = current_tips + _clip_norm(desired - current_tips, TIP_STEP)
        tips = torch.where(valid[..., None], tips, current_tips)
        center, direction = palm_approach_axis(intent, object_up(last))
        palm_goal = center + direction * (PALM_OFFSET + APPROACH_STANDOFF * (1 - near)[:, None])
        palm = current_palm + _clip_norm(palm_goal - current_palm, PALM_STEP)
        # Turn the palm's outward x axis toward the approach direction so the
        # closing side faces the intent; roll about x is left to the residual.
        rotation = _rotation_from_6d(last[:, 18:24])
        x_now = rotation[..., 0]
        axis = torch.linalg.cross(x_now, direction)
        sin = axis.norm(dim=-1, keepdim=True)
        cos = (x_now * direction).sum(-1, keepdim=True)
        angle = torch.atan2(sin, cos).clamp(max=WRIST_TURN[0])
        step = F.normalize(axis, dim=-1, eps=1e-9) * angle
        turned = matrix(exp(step)) @ rotation
        palm_rotation = turned[..., :, :2].reshape(-1, 6)
        if reference is not None:
            # With a valid demonstration the approach follows it alone, from the
            # current endpoint, and its pull fades to zero inside the contact band.
            # The geometric palm goal/turn remains only as a fallback without data.
            has = (reference[3] > 0.05)
            confidence = intent[:, 35:40].clamp_min(0).amax(-1)
            ref_tips, ref_palm, ref_rotation, _ = reference_nominal(
                current_tips, current_palm, last[:, 18:24], reference, distance, confidence)
            # Inside the band the fingertips keep the intent pull (contact regions),
            # the palm pose is the actor's.
            ref_tips = torch.where(valid[..., None], ref_tips + (tips - current_tips) * near[:, None, None],
                                   ref_tips)
            tips = torch.where(has[:, None, None], ref_tips, tips)
            palm = torch.where(has[:, None], ref_palm, palm)
            palm_rotation = torch.where(has[:, None], ref_rotation, palm_rotation)
        return tips, palm, near, palm_rotation

    def forward(self, history, goals, geometry, reference=None):
        residual = torch.tanh(
            self.net(torch.cat((history.flatten(-2), goals.flatten(-2), self.shape(geometry)), -1))
        )
        tips, palm, near, nominal_rotation = self.nominal(history, goals, reference)
        # The residual decides contact once the hand is inside the intent band. Far
        # away it is scaled by the same gate, so it cannot cancel or reverse the
        # nominal approach the way an unbounded residual did in the v2 run.
        gain = (0.15 + 0.85 * near)[:, None]
        fingertips = tips + residual[:, :15].reshape(-1, 5, 3) * (0.06 * gain[:, None])
        palm = palm + residual[:, 15:18] * (0.10 * gain)
        palm_rotation = _rotation_from_6d(nominal_rotation + residual[:, 18:24] * (2 * gain))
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

    def execute(self, state, endpoints, history, goals):
        """Endpoint command -> adapter -> approach bias -> smoothing -> rate limit -> PD targets.

        b_approach: far from the intent, the wrist target follows the commanded
        palm displacement directly (object frame -> world), so approach does not
        depend on a learned IK that may undershoot. The blend hands control to the
        adapter inside the contact band. Far from the object the drive targets are
        capped near open, so the hand arrives open instead of pre-closed.
        """
        near, _ = approach_gate(history[:, -1], goals)
        raw = self.adapter(state, endpoints)
        palm_now = history[:, -1, 15:18]
        bias = apply(state[..., st.OQ], endpoints[..., 15:18] - palm_now)
        far = (1 - near)[..., None]
        wrist = far * (state[..., st.TP] + bias) + (1 - far) * raw[..., :3]
        # Far-field wrist rotation follows the commanded palm rotation change.
        now = _quaternion_from_matrix(_rotation_from_6d(history[:, -1, 18:24]))
        command = _quaternion_from_matrix(_rotation_from_6d(endpoints[..., 18:24]))
        local_delta = mul(command, conj(now))
        world_delta = mul(mul(state[..., st.OQ], local_delta), conj(state[..., st.OQ]))
        biased_q = normalize(mul(world_delta, state[..., st.TQ]))
        blend = log(mul(conj(biased_q), raw[..., 3:7]))
        wrist_q = normalize(mul(biased_q, exp(near[..., None] * blend)))
        upper = raw.new_tensor(DRIVE_UPPER)
        drives = torch.minimum(raw[..., 7:13], upper * (OPEN_DRIVE + (1 - OPEN_DRIVE) * near[..., None]))
        targets = torch.cat((wrist, wrist_q, drives), -1)
        targets = limit_targets(state, smooth_targets(state, targets), near)
        return targets_to_action(state, targets), targets

    def forward(self, history, goals, geometry, state, reference=None):
        endpoints = self.shared(history, goals, geometry, reference)
        action, targets = self.execute(state, endpoints, history, goals)
        return action, targets, endpoints

    def act(self, history, goals, geometry, state, reference=None):
        return self.forward(history, goals, geometry, state, reference)

    def adapter_consistency(self, state, endpoints):
        """Differentiable FK error of the adapter's qpos targets against the commanded endpoints.

        The adapter is a morphology-specific map and is trained only on this loss, never on
        task return. The actor therefore transfers across hands by swapping the adapter.
        """
        targets = self.adapter(state, endpoints)
        drive = torch.stack([self.adapter.fk.expand(targets[..., 7:])[name] for name in JOINT_NAMES], -1)
        # Endpoints are object-frame quantities. Keep the real object pose and replace
        # only the wrist and joints; zero-filling the tail put the object at the origin
        # with a degenerate quaternion, so the loss compared two different frames.
        achieved_state = torch.cat((targets[..., :3], targets[..., 3:7], drive,
                                    state[..., st.Q.stop:].detach()), -1)
        achieved = endpoint_observation(achieved_state, self.adapter.fk)[..., :ENDPOINT_DIM]
        position = (achieved[..., :18] - endpoints[..., :18]).square().sum(-1)
        rotation = log(mul(conj(_quaternion_from_matrix(_rotation_from_6d(endpoints[..., 18:24]))),
                           _quaternion_from_matrix(_rotation_from_6d(achieved[..., 18:24]))))
        return position.mean() + rotation.square().sum(-1).mean(), position.mean()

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


def adapter_demo_loss(policy, current, target):
    """FK consistency plus drive supervision on retargeted (current, target) pairs.

    The object pose is copied from the current state so the target endpoints are
    expressed in the same object frame the adapter sees.
    """
    target = target.clone()
    target[..., st.OP] = current[..., st.OP]
    target[..., st.OQ] = current[..., st.OQ]
    endpoints = endpoint_observation(target, policy.adapter.fk)[..., :ENDPOINT_DIM]
    consistency, position = policy.adapter_consistency(current, endpoints)
    predicted = policy.adapter(current, endpoints)[..., 7:13]
    drives = target[..., st.Q][..., st.DRIVES.to(target.device)]
    drive = (predicted - drives).square().mean()
    return consistency + ADAPTER_DRIVE_WEIGHT * drive, position, drive


ADAPTER_DRIVE_WEIGHT = 0.5


def initialize_inspire_adapter(policy, device, samples=16384, steps=1500, seed=1729, demos=None):
    """Fit the adapter with FK consistency on reachable configurations, not task return.

    ``demos`` (current, target) retargeted pairs add drive supervision so the
    redundant finger map converges to the demonstrated hand shape.
    """
    adapter = policy.adapter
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
    optimizer = torch.optim.Adam(adapter.parameters(), lr=1e-3)
    batch = min(512, samples)
    if demos is not None:
        demo_current, demo_target = (x.to(device) for x in demos)
    for _ in range(steps):
        ids = torch.randint(samples, (batch,), device=device, generator=generator)
        loss, _ = policy.adapter_consistency(base[ids], endpoints[ids])
        if demos is not None:
            pick = torch.randint(len(demo_current), (batch,), device=device, generator=generator)
            demo, _, _ = adapter_demo_loss(policy, demo_current[pick], demo_target[pick])
            loss = loss + demo
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        optimizer.step()
    return float(loss.detach())
