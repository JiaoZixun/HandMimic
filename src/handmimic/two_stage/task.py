"""Low-impact handover, physically certified bearing and geometric path progress."""

import torch

from ..models import state as st
from ..models.endpoint_policy import DRIVE_UPPER
from ..rotations import conj, log, mul

STAGE, ELAPSED, SEGMENT, PROGRESS, COMMON, BEARING_RUN = range(6)
MAX_HOLD, EVER_BORE, DROPPED, END_HOLD, RELEASE_TIME, ASSIST, LOST_TIME = range(6, 13)
ANCHOR_P, ANCHOR_Q = slice(13, 16), slice(16, 20)
SEGMENT_HOLD = 20
TASK_DIM = 21


def initial_task(state, stage=0):
    task = state.new_zeros(len(state), TASK_DIM)
    task[:, STAGE] = stage
    task[:, ANCHOR_P], task[:, ANCHOR_Q] = state[:, st.OP], state[:, st.OQ]
    return task


def release_strength(task, cfg, zero_assistance=False):
    if zero_assistance or cfg.release_mode == "direct":
        return task.new_zeros(len(task))
    return (1 - task[:, RELEASE_TIME] / cfg.assistance_seconds).clamp(0, 1) * (task[:, STAGE] == 1)


def contact_condition(state, info, cfg):
    upper = state.new_tensor(DRIVE_UPPER)
    margin = upper - state[:, st.Q][:, st.DRIVES.to(state.device)]
    # At least one thumb flexion and an independent opposing finger can still close.
    closure = (margin[:, 1] > cfg.closure_margin) & (margin[:, 2:].amax(-1) > cfg.closure_margin)
    weight = info["weight"].clamp_min(0.01)
    peak = info["peak_load"][:, :6].amax(-1)
    impulse = info["impulse"][:, :6].norm(dim=-1).sum(-1)
    return (
        (info["target_common_fraction"] >= 0.5)
        & (info["relative_contact_speed"] <= cfg.max_relative_speed)
        & (state[:, st.WV].norm(dim=-1) <= cfg.max_wrist_speed)
        & (state[:, st.QD].abs().amax(-1) <= cfg.max_joint_speed)
        & (info["penetration"] <= cfg.max_penetration)
        & (peak <= cfg.max_peak_load_weight * weight)
        & (impulse <= cfg.max_impulse_weight_seconds * weight)
        & (info["hand_table"] < 0.1 * weight)
        & (info["self_collision_load"] < 0.1 * weight)
        & closure
    )


def bearing_condition(info, cfg):
    weight = info["weight"].clamp_min(0.01)
    dt = cfg.dt
    active = info["surface_load"][:, 0::3]
    thumb = active[:, :3].sum(-1) > 0.05 * weight
    opposite = active[:, 3:15].sum(-1) > 0.05 * weight
    hand = info["impulse"][:, :6, 2].sum(-1) / dt
    table = info["impulse"][:, 6, 2] / dt
    slip = (info["slip"][:, :6] * info["normal_load"][:, :6]).sum(-1) / info["normal_load"][
        :, :6
    ].sum(-1).clamp_min(1e-6)
    zero = (
        (info["assistance_strength"] == 0)
        & (info["assistance_wrench"].abs().amax(-1) < 1e-8)
        & ~info["object_fixed"]
    )
    return (
        thumb
        & opposite
        & (info["surface_common_fraction"] >= 0.5)
        & (info["opposed"] > 0.5)
        & (hand > 0.45 * weight)
        & (table < 0.15 * weight)
        & (info["clearance"] > cfg.lift_clearance)
        & (slip < cfg.max_slip)
        & zero
    )


def update_task(before, after, task, info, library, ids, cfg):
    # Build columns functionally: writing a view would invalidate multi-step BPTT.
    out = list(task.unbind(-1))
    out[ELAPSED] = task[:, ELAPSED] + cfg.dt
    contact = contact_condition(after, info, cfg)
    out[COMMON] = torch.where(contact, task[:, COMMON] + cfg.dt, torch.zeros_like(task[:, COMMON]))
    handover = (
        (task[:, STAGE] == 0)
        & (out[COMMON] + 1e-6 >= cfg.handover_seconds)
        & (task[:, COMMON] + 1e-6 < cfg.handover_seconds)
    )
    bearing = bearing_condition(info, cfg) & (task[:, STAGE] == 1)
    out[BEARING_RUN] = torch.where(
        bearing,
        (torch.round(task[:, BEARING_RUN] / cfg.dt) + 1) * cfg.dt,
        torch.zeros_like(task[:, BEARING_RUN]),
    )
    certified = out[BEARING_RUN] + 1e-6 >= cfg.certify_seconds
    out[MAX_HOLD] = torch.maximum(task[:, MAX_HOLD], out[BEARING_RUN])
    out[EVER_BORE] = torch.maximum(task[:, EVER_BORE], certified.to(task.dtype))
    out[LOST_TIME] = torch.where(
        (task[:, EVER_BORE] > 0) & ~bearing,
        task[:, LOST_TIME] + cfg.dt,
        torch.zeros_like(task[:, LOST_TIME]),
    )
    out[DROPPED] = torch.maximum(
        task[:, DROPPED], (out[LOST_TIME] >= cfg.bearing_loss_seconds).to(task.dtype)
    )
    out[RELEASE_TIME] = task[:, RELEASE_TIME] + cfg.dt * (task[:, STAGE] == 1)
    out[ASSIST] = info["assistance_strength"]
    segment = task[:, SEGMENT].long()
    p0, q0, p1, q1 = library.segment(ids, segment, task)
    line = p1 - p0
    turn = log(mul(conj(q0), q1))
    real_turn = log(mul(conj(q0), after[:, st.OQ]))
    length2 = line.square().sum(-1)
    angle2 = turn.square().sum(-1)
    alpha_p = ((after[:, st.OP] - p0) * line).sum(-1) / length2.clamp_min(1e-10)
    alpha_q = (real_turn * turn).sum(-1) / angle2.clamp_min(1e-10)
    w_p, w_q = length2.sqrt() / 0.05, angle2.sqrt() / 0.5
    alpha = ((w_p * alpha_p + w_q * alpha_q) / (w_p + w_q).clamp_min(1e-8)).clamp(0, 1)
    stationary = (length2 < 1e-10) & (angle2 < 1e-8)
    at_end = ((after[:, st.OP] - p1).norm(dim=-1) < 0.012) & (
        log(mul(conj(q1), after[:, st.OQ])).norm(dim=-1) < 0.12
    )
    # Stationary source intervals consume their source duration only while bearing.
    hold = torch.where(
        stationary & at_end & certified,
        task[:, SEGMENT_HOLD] + cfg.dt,
        torch.zeros_like(task[:, SEGMENT_HOLD]),
    )
    duration = (
        library.segment_duration(ids, segment)
        if hasattr(library, "segment_duration")
        else torch.full_like(hold, cfg.dt)
    )
    alpha = torch.where(stationary, (hold / duration.clamp_min(cfg.dt)).clamp(0, 1), alpha)
    projected = p0 + alpha[:, None] * line
    corridor = ((after[:, st.OP] - projected).norm(dim=-1) < 0.035) & (
        log(mul(conj(q0), after[:, st.OQ])).norm(dim=-1) < turn.norm(dim=-1) + 0.35
    )
    # A jump ahead cannot be cashed in over subsequent stationary control steps.
    delta_p = ((after[:, st.OP] - before[:, st.OP]) * line).sum(-1) / length2.clamp_min(1e-10)
    before_turn = log(mul(conj(q0), before[:, st.OQ]))
    delta_q = ((real_turn - before_turn) * turn).sum(-1) / angle2.clamp_min(1e-10)
    delta = ((w_p * delta_p + w_q * delta_q) / (w_p + w_q).clamp_min(1e-8)).clamp_min(0)
    previous = (task[:, PROGRESS] * (library.lengths[ids] - 1) - segment).clamp(0, 1)
    candidate = torch.minimum(alpha, previous + delta)
    candidate = torch.where((segment == 0) | stationary, alpha, candidate)
    advance = (candidate >= 0.99) & corridor & certified
    max_segment = library.lengths[ids] - 2
    out[SEGMENT] = torch.minimum(segment + advance.long(), max_segment).to(task.dtype)
    out[SEGMENT_HOLD] = torch.where(advance, torch.zeros_like(hold), hold)
    progress = (segment + candidate * corridor) / (library.lengths[ids] - 1).clamp_min(1)
    out[PROGRESS] = torch.where(
        certified, torch.maximum(task[:, PROGRESS], progress), task[:, PROGRESS]
    )
    final = (segment == max_segment) & ((out[PROGRESS] >= 1 - 1e-6) | advance) & at_end & bearing
    out[PROGRESS] = torch.where(final, torch.ones_like(progress), out[PROGRESS])
    out[END_HOLD] = torch.where(
        final & bearing, task[:, END_HOLD] + cfg.dt, torch.zeros_like(progress)
    )
    success = (out[END_HOLD] + 1e-6 >= cfg.terminal_hold_seconds) & (
        out[MAX_HOLD] + 1e-6 >= cfg.hold_seconds
    )
    failed = (~info["valid"]) | (out[DROPPED] > 0) | (info["penetration"] > 0.02)
    timeout = out[ELAPSED] >= cfg.episode_seconds
    return torch.stack(out, -1), dict(
        handover=handover,
        bearing=bearing,
        success=success,
        terminated=failed | success,
        truncated=timeout & ~failed & ~success,
    )


def potential(surface, state, patches, confidence):
    gap, quality = surface.patch_geometry(state, patches, confidence)
    valid = confidence > 0.01

    def function_distance(a, b):
        d = gap[:, a:b].masked_fill(~valid[:, a:b], 10.0)
        w = torch.softmax(-d / 0.01, dim=-1)
        return torch.where(valid[:, a:b].any(-1), (w * d).sum(-1), torch.zeros_like(d[:, 0]))

    # Equal weight on necessary functions; a good thumb cannot hide a distant opponent.
    thumb, opposite = function_distance(0, 3), function_distance(3, 15)
    distance = 0.5 * (thumb + opposite)
    # Smooth and bounded while retaining a far-field gradient. Missing functions
    # carry no potential; they never create a large positive terminal offset.
    return -distance / (distance + 0.15), dict(distance=distance, quality=quality)


def transition_reward(
    surface, before, after, task, next_task, info, events, patches, confidence, cfg, imagined=False
):
    phi0, _ = potential(surface, before, patches, confidence)
    phi1, geometry = potential(surface, after, patches, confidence)
    # True failures/successes are terminal; time limits bootstrap the unchanged potential.
    terminal = events["terminated"] | (events["handover"] & (task[:, STAGE] == 0))
    shape = cfg.gamma * torch.where(terminal, torch.zeros_like(phi1), phi1) - phi0
    weight = info["weight"].clamp_min(0.01)
    target = info["target_surface_load"][:, 0::3]
    contact = torch.minimum(
        (target[:, :3].sum(-1) / weight).clamp(max=1),
        (target[:, 3:15].sum(-1) / weight).clamp(max=1),
    )
    slow = torch.exp(-info["relative_contact_speed"] / 0.05)
    table = (info["impulse"][:, 6, 2] / (cfg.dt * weight)).clamp(0, 1)
    support = (info["impulse"][:, :6, 2].sum(-1) / (cfg.dt * weight)).clamp(0, 1)
    unload = (1 - table) * support * contact
    slip = (info["slip"][:, :6] * info["normal_load"][:, :6]).sum(-1) / info["normal_load"][
        :, :6
    ].sum(-1).clamp_min(1e-6)
    peak = info["peak_load"][:, :6].amax(-1) / weight
    cost = (
        20 * info["penetration"]
        + (0.05 * (peak - 2).clamp_min(0))
        + 0.05 * info["hand_table"] / weight
        + 0.05 * info["self_collision_load"] / weight
        + 0.1 * slip * contact
    )
    a = (task[:, STAGE] == 0).to(before.dtype)
    progress = (next_task[:, PROGRESS] - task[:, PROGRESS]).clamp_min(0)
    # Learned probabilities give imagination a gradient without certifying physics.
    bearing = (
        info.get("bearing_probability", events["bearing"].to(before.dtype))
        if imagined
        else events["bearing"].to(before.dtype)
    )
    reward = (
        a * (shape + cfg.dt * 0.2 * contact * slow)
        + (1 - a)
        * (cfg.dt * (0.3 * unload + 0.2 * contact * slow + 0.3 * bearing) + 8 * progress * bearing)
        - cfg.dt * cost
    )
    reward += cfg.success_reward * (events["success"] | events["handover"]).to(before.dtype)
    reward -= cfg.failure_cost * (
        events["terminated"] & ~events["success"] & ~events["handover"]
    ).to(before.dtype)
    return torch.nan_to_num(
        reward, nan=-cfg.failure_cost, posinf=-cfg.failure_cost, neginf=-cfg.failure_cost
    ), geometry


def outcome(task, cfg):
    if task[MAX_HOLD] + 1e-6 < cfg.certify_seconds:
        return "never_bore"
    if task[DROPPED] > 0:
        return "dropped"
    if (
        task[PROGRESS] >= 1
        and task[END_HOLD] + 1e-6 >= cfg.terminal_hold_seconds
        and task[MAX_HOLD] + 1e-6 >= cfg.hold_seconds
    ):
        return "completed"
    return "bore_incomplete"
