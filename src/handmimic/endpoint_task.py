"""Fixed-frame HOI endpoint intent and physical grasp/transport shaping."""

import torch
from .models import state as st
from .models.endpoint_policy import endpoint_observation
from .object_task import (
    ANCHOR_P,
    ANCHOR_Q,
    DURATION,
    ELAPSED,
    FINAL_HOLD,
    LATCH,
    LOSS_TIME,
    MARKS,
    TAU,
    ObjectRewards,
    initial_task,
)
from .interaction import smoothstep
from .rotations import apply, conj, exp, log, mul


ENDPOINT_FEATURE_DIM = endpoint_observation(st.initial_state(1)).shape[-1]
PREVIOUS_P = slice(26, 29)
PREVIOUS_Q = slice(29, 33)
SEGMENT_HOLD = 33
ENDPOINT_TASK_DIM = 34


def initial_endpoint_task(state):
    return torch.cat(
        (
            initial_task(state),
            state[..., st.OP],
            state[..., st.OQ],
            state.new_zeros(*state.shape[:-1], 1),
        ),
        -1,
    )


def endpoint_features(state, task, context=None):
    """Shared policy history contains endpoints and object/task signals, never qpos."""
    return endpoint_observation(state, task=task)


def update_endpoint_task(state, task, bearing, library, ids, dt=0.02, certify_seconds=0.12):
    """Advance one ordered path segment only by measured object SE(3) progress.

    Marks store monotone fractional progress on the active segment. A static
    object cannot collect overlapping future waypoints as the reference clock
    advances. Zero-motion reference segments require their scheduled hold time.
    """
    duration = bearing * (task[..., DURATION] + dt)
    certified = bearing * smoothstep((duration - certify_seconds + dt) / dt)
    latch = task[..., LATCH] + (1 - task[..., LATCH]) * certified
    elapsed = task[..., ELAPSED] + dt
    tau = (task[..., TAU] + dt * latch).minimum((library.lengths[ids] - 1) * library.dt)
    landmarks = library.landmarks(ids, task)
    valid_count = landmarks["valid"].sum(-1).long().clamp_min(1)
    previous = task[..., MARKS].clamp(0, 1)
    complete = (previous >= 1 - 1e-6) | (landmarks["valid"] <= 0)
    has_incomplete = (~complete).any(-1)
    k = (~complete).to(torch.int64).argmax(-1)
    k = torch.minimum(k, valid_count - 1)
    row = torch.arange(len(state), device=state.device)
    end_p = landmarks["position"][row, k]
    end_q = landmarks["quaternion"][row, k]
    end_t = landmarks["time"][row, k]
    prior_k = (k - 1).clamp_min(0)
    start_p = torch.where(
        (k > 0)[..., None], landmarks["position"][row, prior_k], task[..., ANCHOR_P]
    )
    start_q = torch.where(
        (k > 0)[..., None], landmarks["quaternion"][row, prior_k], task[..., ANCHOR_Q]
    )
    segment_p = end_p - start_p
    segment_r = log(mul(conj(start_q), end_q))
    actual_r = log(mul(conj(start_q), state[..., st.OQ]))
    previous_r = log(mul(conj(start_q), task[..., PREVIOUS_Q]))
    p2, r2 = segment_p.square().sum(-1), segment_r.square().sum(-1)
    moving_p, moving_r = p2 > 1e-10, r2 > 1e-8
    alpha_p = ((state[..., st.OP] - start_p) * segment_p).sum(-1) / p2.clamp_min(1e-8)
    alpha_r = (actual_r * segment_r).sum(-1) / r2.clamp_min(1e-8)
    alpha_p, alpha_r = alpha_p.clamp(0, 1), alpha_r.clamp(0, 1)
    alpha = torch.minimum(
        torch.where(moving_p, alpha_p, torch.ones_like(alpha_p)),
        torch.where(moving_r, alpha_r, torch.ones_like(alpha_r)),
    )
    expected_p = start_p + alpha[..., None] * segment_p
    expected_q = mul(start_q, exp(alpha[..., None] * segment_r))
    corridor = ((state[..., st.OP] - expected_p).norm(dim=-1) <= 0.035) & (
        log(mul(conj(expected_q), state[..., st.OQ])).norm(dim=-1) <= 0.35
    )
    zero_segment = ~moving_p & ~moving_r
    start_t = torch.where(k > 0, landmarks["time"][row, prior_k], torch.zeros_like(end_t))
    phase_window = (tau >= start_t - 0.25) & (tau <= end_t + 0.5)
    at_hold = (log(mul(conj(end_q), state[..., st.OQ])).norm(dim=-1) <= 0.15) & (
        (state[..., st.OP] - end_p).norm(dim=-1) <= 0.015
    )
    hold_time = torch.where(
        zero_segment & at_hold & (bearing > 0.5),
        task[..., SEGMENT_HOLD] + dt,
        torch.zeros_like(tau),
    )
    scheduled_hold = (hold_time >= end_t - start_t) & (tau >= end_t)
    # Credit only measured forward displacement since the last physical state.
    # Jumping ahead then waiting cannot complete successive overlapping segments.
    dp = ((state[..., st.OP] - task[..., PREVIOUS_P]) * segment_p).sum(-1) / p2.clamp_min(1e-10)
    dr = ((actual_r - previous_r) * segment_r).sum(-1) / r2.clamp_min(1e-8)
    delta = torch.minimum(
        torch.where(moving_p, dp, torch.ones_like(dp)),
        torch.where(moving_r, dr, torch.ones_like(dr)),
    ).clamp_min(0)
    candidate = torch.minimum(alpha, previous[row, k] + delta)
    candidate = torch.where(zero_segment, scheduled_hold.to(state.dtype), candidate)
    evidence = smoothstep((bearing - 0.1) / 0.4)
    candidate = torch.where(
        corridor & phase_window & has_incomplete, candidate * evidence, previous[row, k]
    )
    updated = torch.maximum(previous[row, k], candidate).clamp(0, 1)
    updated = torch.where(updated >= 1 - 1e-6, torch.ones_like(updated), updated)
    marks = previous.scatter(-1, k[..., None], updated[..., None])
    marks = torch.where(landmarks["valid"] > 0, marks, torch.zeros_like(marks))
    hold_time = torch.where(updated >= 1 - 1e-6, torch.zeros_like(hold_time), hold_time)
    progress = marks.sum(-1) / valid_count.to(state.dtype)

    goal = library.reference(
        ids, task, offset=(library.lengths[ids] - 1) * library.dt - task[..., TAU]
    )
    distance = (state[..., st.OP] - goal["position"]).norm(dim=-1)
    angle = log(mul(conj(goal["quaternion"]), state[..., st.OQ])).norm(dim=-1)
    end = (
        smoothstep((progress - 0.90) / 0.09)
        * bearing
        * (1 - smoothstep((distance - 0.01) / 0.01))
        * (1 - smoothstep((angle - 0.10) / 0.16))
        * smoothstep((tau - (library.lengths[ids] - 1) * library.dt + 0.02) / 0.04)
    )
    hold = end * (task[..., FINAL_HOLD] + dt)
    loss_time = ((1 - bearing) * latch * (task[..., LOSS_TIME] + dt))[..., None]
    return torch.cat(
        (
            task[..., :TAU],
            tau[..., None],
            elapsed[..., None],
            latch[..., None],
            duration[..., None],
            bearing[..., None],
            hold[..., None],
            marks,
            loss_time,
            state[..., st.OP],
            state[..., st.OQ],
            hold_time[..., None],
        ),
        -1,
    )


class EndpointRewards(ObjectRewards):
    """Object trajectory reward conditioned on a static HOI patch intersection."""

    require_opposition = False

    def __init__(self, cfg, library):
        super().__init__(cfg, library)
        if not hasattr(library, "fixed_intent_anchor"):
            raise ValueError("endpoint task requires cached fixed-frame contact intentions")
        if (library.fixed_intent_confidence.amax(-1) < 0.05).any():
            raise ValueError("every endpoint-task clip needs at least one valid HOI contact region")

    def affordance_match(self, state, task, ids, geometry, local=None):
        local = self.geometry.local(state, geometry) if local is None else local
        points = apply(
            conj(state[..., st.OQ])[..., None, :].expand(*local["points"].shape[:-1], 4),
            local["points"] - state[..., None, st.OP],
        )
        # Score measured fingertips, not predicted endpoint actions or palm probes.
        probes = points[..., :5, :]
        anchors = self.library.fixed_intent_anchor[ids]
        radii = self.library.fixed_intent_radius[ids]
        confidence = self.library.fixed_intent_confidence[ids]
        d2 = (probes - anchors).square().sum(-1)
        # Rational tails retain an approach gradient far outside the contact band.
        per_finger = 1 / (1 + d2 / (radii.square() + 0.025**2))
        score = (per_finger * confidence).sum(-1) / confidence.sum(-1).clamp_min(1e-6)
        valid = (confidence.amax(-1) > 0.05).to(state.dtype)
        return score * valid, valid
