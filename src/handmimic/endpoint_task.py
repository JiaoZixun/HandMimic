"""Fixed-frame HOI endpoint intent and physical grasp/transport shaping."""

import torch
from .models import state as st
from .models.endpoint_policy import (
    endpoint_observation, intent_edge_distance, reference_guidance,
)
from .rewards import physical_grasp_terms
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
CONTACT_LOAD_TARGET = 0.5
CONTACT_ABSENT_LOAD = 0.05
CONTACT_ABSENT_STEPS = 10


def contact_absence_step(counter, survival, edge, confidence, normal_load, weight):
    """Truncate imagination after consecutive missing expected contacts, without a cost."""
    expected = ((confidence > 0.05) & (edge <= 0.02)).any(-1)
    absent = expected & (normal_load[..., :5].sum(-1) / weight < CONTACT_ABSENT_LOAD)
    counter = torch.where(absent, counter + 1, torch.zeros_like(counter))
    survival = survival * (counter < CONTACT_ABSENT_STEPS).to(survival.dtype)
    return counter, survival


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
    # Windowed evidence: an exponential mean with time constant certify_seconds.
    # Strength and duration are decoupled; a steady soft b=0.8 reaches 0.8 instead
    # of stalling below a duration threshold as the old D'=b(D+dt) recursion did.
    rate = min(1.0, dt / max(certify_seconds, dt))
    duration = task[..., DURATION] + rate * (bearing - task[..., DURATION])
    certified = bearing * smoothstep((duration - 0.6) / 0.2)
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
    # Magnitude-weighted joint progress: translate-then-rotate inside one segment
    # advances instead of being pinned to the slower component by a minimum.
    w_p = p2.sqrt() / 0.05 * moving_p
    w_r = r2.sqrt() / 0.5 * moving_r
    w_sum = (w_p + w_r).clamp_min(1e-8)
    alpha = torch.where(moving_p | moving_r, (w_p * alpha_p + w_r * alpha_r) / w_sum,
                        torch.ones_like(alpha_p))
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
    delta = ((w_p * dp + w_r * dr) / w_sum).clamp_min(0)
    candidate = torch.minimum(alpha, previous[row, k] + delta)
    # Lift-off displacement made before the hard certificate (clearance threshold)
    # is kept: on the first segment the projection from the rest anchor is used.
    candidate = torch.where(k == 0, alpha, candidate)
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


def _smooth_linear(d, scale=0.02):
    return torch.sqrt(d.square() + scale**2) - scale


class EndpointRewards(ObjectRewards):
    """Approach -> effective contact -> tracking, on the fixed HOI intent regions.

    * Approach uses the confidence-weighted fingertip distance to the intent
      region *boundary* with a near-linear kernel, so the far field keeps a
      gradient and the hand is not rewarded for touching arbitrary surface.
    * There is no time-gated "press harder" cost. Saturating continuous load
      rewards correct contact before bearing, alongside physical support and
      low-speed in-region contact. Off-intent load, impact and drift are costed.
    """

    require_opposition = False
    # Hyperbolic kernel 1 / (1 + d / REACH_SCALE): never truncated, so an escaped
    # hand is still pulled back (slope 0.055/m at 1.5 m), and most of its range lies
    # in the approach itself. A desktop start (~0.45 m) scores ~0.25 and the band 1,
    # so approach is worth ~0.75 of potential; the v3 linear kernel over 1.5 m gave
    # the start 0.92 and the whole approach only ~0.08.
    REACH_SCALE = 0.15

    def __init__(self, cfg, library):
        super().__init__(cfg, library)
        if not hasattr(library, "fixed_intent_anchor"):
            raise ValueError("endpoint task requires cached fixed-frame contact intentions")
        if (library.fixed_intent_confidence.amax(-1) < 0.05).any():
            raise ValueError("every endpoint-task clip needs at least one valid HOI contact region")

    def _intent(self, ids):
        lib = self.library
        return torch.cat((lib.fixed_intent_anchor[ids].flatten(-2), lib.fixed_intent_normal[ids].flatten(-2),
                          lib.fixed_intent_radius[ids], lib.fixed_intent_confidence[ids]), -1)

    def _tips(self, state, local):
        points = local["points"][..., :5, :]
        return apply(conj(state[..., st.OQ])[..., None, :].expand(*points.shape[:-1], 4),
                     points - state[..., None, st.OP])

    def intent_terms(self, state, ids, local, signed=False):
        intent = self._intent(ids)
        tips = self._tips(state, local)
        distance, edge = intent_edge_distance(tips, intent)
        if signed:
            # Contact labels need the signed boundary; keep existing smooth rewards unchanged.
            anchors = intent[..., :15].reshape(*intent.shape[:-1], 5, 3)
            edge = (tips - anchors).norm(dim=-1) - intent[..., 30:35]
        confidence = intent[..., 35:40].clamp_min(0) * (intent[..., 35:40] > 0.05)
        weights = confidence / confidence.sum(-1, keepdim=True).clamp_min(1e-6)
        return distance, edge, weights

    def contact_match(self, state, ids, info, local):
        """Reward loaded fingers inside current regions; off-region load is costed separately.

        Labels come from current hand geometry, so outside fingers are unlabeled rather
        than negative targets. Their load is penalized separately by ``cost()``.
        """
        _, edge, _ = self.intent_terms(state, ids, local, signed=True)
        valid = self._intent(ids)[..., 35:40] > 0.05
        inside = edge <= 0
        load = info["normal_load"][..., :5].clamp_min(0) / info["weight"].clamp_min(0.01)[..., None]
        contact = smoothstep(load / CONTACT_LOAD_TARGET)
        in_region_load = (valid & inside).to(state.dtype) * contact
        return in_region_load.sum(-1) / (valid.to(state.dtype).sum(-1) + 1e-6)

    def reference_tracking(self, state, ids, local, edge):
        """Decaying match to the retargeted approach pose; zero once inside the intent band."""
        if not hasattr(self.library, "hand_reference_at"):
            return state.new_zeros(len(state))
        current = endpoint_observation(state)[..., :24]
        tips, palm, _, valid = self.library.hand_reference_at(ids, current)
        distance, _, _ = self.intent_terms(state, ids, local)
        weight = reference_guidance(distance) * valid
        palm_weight = weight
        tip_error = (endpoint_observation(state)[..., :15].reshape(*state.shape[:-1], 5, 3) - tips).norm(dim=-1).mean(-1)
        palm_error = (current[..., 15:18] - palm).norm(dim=-1)
        return weight * torch.exp(-tip_error / 0.04) + palm_weight * torch.exp(-palm_error / 0.06)

    def reach(self, state, geometry, local=None, ids=None):
        if ids is None:
            return super().reach(state, geometry, local)
        local = self.geometry.local(state, geometry) if local is None else local
        distance, _, _ = self.intent_terms(state, ids, local)
        score = 1 / (1 + _smooth_linear(distance) / self.REACH_SCALE)
        return score, distance

    def affordance_match(self, state, task, ids, geometry, local=None):
        local = self.geometry.local(state, geometry) if local is None else local
        _, edge, weights = self.intent_terms(state, ids, local)
        score = (weights * torch.exp(-(edge / 0.01).square())).sum(-1)
        valid = (weights.sum(-1) > 0).to(state.dtype)
        return score * valid, valid

    def contact_split(self, state, ids, info, local):
        """In-region (low-speed) and off-region hand load, normalised by weight."""
        _, edge, weights = self.intent_terms(state, ids, local)
        weight = info["weight"].clamp_min(0.01)
        load = info["normal_load"][..., :5].clamp_min(0) / weight[..., None]
        inside = 1 - smoothstep((edge - 0.008) / 0.012)
        speed = info.get("normal_speed", torch.zeros_like(info["normal_load"]))[..., :5]
        gentle = 1 - smoothstep((speed - 0.10) / 0.20)
        good = (weights.gt(0) * inside * gentle * smoothstep(load / 0.15)).sum(-1) / weights.gt(0).sum(-1).clamp_min(1)
        off = ((1 - inside) * load).sum(-1)
        palm = info["normal_load"][..., 5].clamp_min(0) / weight
        impact = (smoothstep(load / 0.05) * torch.relu(speed - 0.15)).sum(-1)
        return good, off, palm, impact

    def potential(self, state, task, ids, geometry, info, local=None):
        local = self.geometry.local(state, geometry) if local is None else local
        reach, _ = self.reach(state, geometry, local, ids)
        affordance, affordance_valid = self.affordance_match(state, task, ids, geometry, local)
        good, _, _, _ = self.contact_split(state, ids, info, local)
        _, edge, _ = self.intent_terms(state, ids, local)
        physical = physical_grasp_terms(info)
        bearing = self.bearing(info)
        support = (0.35 * physical["hand_support"]
                   + 0.30 * torch.minimum(physical["hand_support"], physical["unload"])
                   + 0.35 * bearing)
        progress = task[..., MARKS].sum(-1) / self.library.landmark_valid[ids].sum(-1).clamp_min(1)
        hold = smoothstep(task[..., FINAL_HOLD] / self.cfg.hold_seconds)
        phi = 1.0 * reach + 0.5 * affordance + 0.3 * good + support + 1.2 * progress + 0.7 * hold
        reference = self.reference_tracking(state, ids, local, edge)
        phi = phi + 0.5 * reference
        contact_match = self.contact_match(state, ids, info, local)
        thumb_valid = (self._intent(ids)[..., 35] > 0.05).to(state.dtype)
        contact_opposition = info["opposed"] * thumb_valid
        phi = phi + 0.5 * contact_match + 0.3 * contact_opposition
        return phi, dict(reach=reach, opposition=torch.zeros_like(reach), bearing=bearing,
                         affordance=affordance, affordance_valid=affordance_valid,
                         intent_contact=good, support=support, path=progress,
                         hold=task[..., FINAL_HOLD], reference_tracking=reference,
                         contact_match=contact_match, contact_opposition=contact_opposition)

    def cost(self, state, before, action, task, ids, geometry, info, local=None):
        local = self.geometry.local(state, geometry) if local is None else local
        _, distance = self.reach(state, geometry, local, ids)
        _, off, palm, impact = self.contact_split(state, ids, info, local)
        ref = self.library.reference(ids, task)
        pos = (state[..., st.OP] - ref["position"]).square().sum(-1)
        angle = log(mul(conj(ref["quaternion"]), state[..., st.OQ]))
        path = pos / (pos + 0.03**2) + 0.25 * (1 - torch.cos(angle.norm(dim=-1)))
        b = self.bearing(info)
        latch = task[..., LATCH]
        drift = ((state[..., st.OP] - task[..., ANCHOR_P]).square().sum(-1) + 1e-8).sqrt()
        tilt = log(mul(conj(task[..., ANCHOR_Q]), state[..., st.OQ])).norm(dim=-1)
        # Pre-grasp: moving the object without support is a push/roll, not progress.
        pre = (1 - latch) * (1 - b)
        disturbance = pre * (0.25 * smoothstep(drift / 0.05) + 0.15 * smoothstep(tilt / 0.5))
        contact_cost = (0.15 * smoothstep(off / 0.3) + 0.05 * pre * smoothstep(palm / 0.5)
                        + 0.2 * torch.tanh(impact / 0.3))
        raw = (0.02 + disturbance + contact_cost
               + latch * (0.18 * (1 - b) + 0.15 * path)
               + 0.03 * (action - before[..., st.PA]).square().mean(-1))
        ordinary = 0.5 * self.cfg.dt * torch.tanh(raw / 0.5)
        weight = info["weight"].clamp_min(0.01)
        peak = info.get("peak_load", info["normal_load"])[..., :6].amax(-1) / weight
        safety = (0.1 * torch.relu(peak - 3).square() + 10 * info["penetration"]
                  + 0.05 * info.get("hand_table", torch.zeros_like(b)) / weight) * self.cfg.dt
        return ordinary + safety, path, dict(
            reach_cost=distance, affordance_valid=self._intent(ids)[..., 35:40].amax(-1).gt(0.05).float(),
            off_intent_load=off, palm_load_ratio=palm, impact_speed=impact,
            pregrasp_disturbance=disturbance, object_drift=drift,
            hand_load_ratio=info["normal_load"][..., :6].sum(-1) / weight,
            upward_impulse_ratio=info["impulse"][..., :6, 2].sum(-1) / (weight * self.cfg.dt),
            table_impulse_ratio=info["impulse"][..., 6, 2] / (weight * self.cfg.dt),
        )
