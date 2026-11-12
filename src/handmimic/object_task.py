"""Continuous object-effect task, potential shaping and independent physical certification."""

import torch
from torch import nn
from .models import state as st
from .interaction import InteractionGeometry, smoothstep
from .rotations import apply, conj, mul, log
from .rewards import physical_grasp_terms

ANCHOR_P, ANCHOR_Q = slice(0, 3), slice(3, 7)
TAU, ELAPSED, LATCH, DURATION, BEARING, FINAL_HOLD = 7, 8, 9, 10, 11, 12
MARKS = slice(13, 25)
LOSS_TIME = 25
TASK_DIM = 26
FEATURE_DIM = st.FEATURE_DIM + TASK_DIM + 7
GOAL_DIM = 36


def physical_bearing(info, require_opposition=True):
    p = physical_grasp_terms(info)
    weight = info["weight"].clamp_min(0.01)
    loads = info["normal_load"]
    thumb = smoothstep((loads[..., 0] / weight - 0.02) / 0.10)
    other = smoothstep((loads[..., 1:5].sum(-1) / weight - 0.02) / 0.10)
    simultaneous = smoothstep(info["opposed"] / 0.6)
    slip = 1 - smoothstep((p["slip"] - 0.02) / 0.03)
    clear = smoothstep((info["clearance"] - 0.006) / 0.006)
    contact = thumb * other * simultaneous if require_opposition else smoothstep(
        (loads[..., :6].sum(-1) / weight - 0.02) / 0.10
    )
    return contact * p["hand_support"] * p["unload"] * clear * slip


def initial_task(state):
    return torch.cat(
        (state[..., st.OP], state[..., st.OQ], state.new_zeros(*state.shape[:-1], TASK_DIM - 7)), -1
    )


def features(state, task, context=None):
    # Only proprioception/object pose, task estimate, table height and actuator ranges.
    height = (
        -state[..., st.WP][..., 2:3]
        if context is None
        else context[..., 18:19] - state[..., st.WP][..., 2:3]
    )
    return torch.cat(
        (
            st.features(state),
            task[..., :3] - state[..., st.OP],
            task[..., 3:7],
            task[..., 7:13] / 10,
            task[..., MARKS],
            task[..., LOSS_TIME:LOSS_TIME + 1],
            height,
            state.new_tensor([1.308, 0.5997, 1.47, 1.47, 1.47, 1.47]).expand(*state.shape[:-1], 6),
        ),
        -1,
    )


class BearingEstimator(nn.Module):
    """Observable clock evidence; calibrated against simulator loads but never reads them."""

    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(st.FEATURE_DIM * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -4)

    def logits(self, before, after):
        return self.net(torch.cat((st.features(before), st.features(after)), -1)).squeeze(-1)

    def forward(self, before, after):
        return smoothstep((self.logits(before, after).sigmoid() - 0.5) / 0.35)


def update_task(state, task, bearing, library, ids, dt=0.02):
    duration = bearing * (task[..., DURATION] + dt)
    # Real rollouts pass a physical certificate; imagination passes differentiable evidence.
    latch = task[..., LATCH] + (1 - task[..., LATCH]) * bearing
    elapsed = task[..., ELAPSED] + dt
    tau = (task[..., TAU] + dt * latch).minimum(
        (library.lengths[ids] - 1) * library.dt
    )
    ref_marks = library.landmarks(ids, task)
    dp = (state[..., None, st.OP] - ref_marks["position"]).norm(dim=-1)
    dq = log(
        mul(
            conj(ref_marks["quaternion"]),
            state[..., None, st.OQ].expand_as(ref_marks["quaternion"]),
        )
    ).norm(dim=-1)
    pose = (1 - smoothstep((dp - 0.015) / 0.025)) * (1 - smoothstep((dq - 0.15) / 0.25))
    window = 1 - smoothstep((torch.abs(tau[..., None] - ref_marks["time"]) - 0.25) / 0.25)
    old = task[..., MARKS]
    previous = torch.cat((torch.ones_like(old[..., :1]), old[..., :-1]), -1)
    marks = old + (1 - old) * previous * pose * window * bearing[..., None]
    marks = torch.where(ref_marks["valid"] > 0, marks, torch.zeros_like(marks))
    progress = marks.sum(-1) / ref_marks["valid"].sum(-1).clamp_min(1)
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
    return torch.cat(
        (
            task[..., :7],
            tau[..., None],
            elapsed[..., None],
            latch[..., None],
            duration[..., None],
            bearing[..., None],
            hold[..., None],
            marks,
            ((1 - bearing) * latch * (task[..., LOSS_TIME] + dt))[..., None],
        ),
        -1,
    )


class ObjectRewards:
    require_opposition = True

    def bearing(self, info):
        return physical_bearing(info, require_opposition=self.require_opposition)

    def __init__(self, cfg, library):
        self.cfg, self.library = cfg, library
        self.geometry = InteractionGeometry()
        self.geometry.configure_sdf(
            library.object_dir / "geometry_v2.npz", library.device
        )

    def reach(self, state, geometry, local=None):
        # Use live FK hand samples and the object SDF; no object-specific pose set.
        local = self.geometry.local(state, geometry) if local is None else local
        distance = local["distance"][..., :15]
        weight = torch.softmax(-distance / 0.03, -1)
        distance = (weight * distance).sum(-1)
        return 1 / (1 + distance / 0.08), distance

    def opposition(self, state, geometry, local=None):
        local = self.geometry.local(state, geometry) if local is None else local
        scores = 1 / (1 + (local["distance"] / 0.025).square())
        thumb = scores[..., [0, 5, 10]]
        other = scores[..., [1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14]]
        tw = torch.softmax(thumb / 0.15, -1)
        ow = torch.softmax(other / 0.15, -1)
        normals = local["normal"]
        tn = (tw[..., None] * normals[..., [0, 5, 10], :]).sum(-2)
        on = (ow[..., None] * normals[..., [1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14], :]).sum(-2)
        opposite = (1 - (tn * on).sum(-1)) * 0.5
        return (tw * thumb).sum(-1) * (ow * other).sum(-1) * opposite

    def affordance_match(self, state, task, ids, geometry, local=None):
        labels = self.library.affordance_at(ids, self.library.affordance_seconds(task))
        local = self.geometry.local(state, geometry) if local is None else local
        points = apply(
            conj(state[..., st.OQ])[..., None, :].expand(*local["points"].shape[:-1], 4),
            local["points"] - state[..., None, st.OP],
        )
        finger_points = points[..., :15, :].reshape(*points.shape[:-2], 3, 5, 3)
        d2 = (finger_points - labels["anchor"][..., None, :, :]).square().sum(-1)
        # Rational distance has a useful approach gradient outside the contact band.
        kernel = 1 / (1 + d2 / 0.025**2)
        fingers = kernel.amax(-2)
        confidence = labels["confidence"]
        score = (fingers * confidence).sum(-1) / confidence.sum(-1).clamp_min(1e-6)
        valid = labels["valid"]
        return score * valid, valid

    def potential(self, state, task, ids, geometry, info, local=None):
        local = self.geometry.local(state, geometry) if local is None else local
        reach, _ = self.reach(state, geometry, local)
        opposition = self.opposition(state, geometry, local)
        physical = physical_grasp_terms(info)
        bearing = self.bearing(info)
        support = physical["opposed"] * (
            0.35 * physical["hand_support"] + 0.3 * physical["unload"] + 0.35 * physical["lift"]
        )
        if not self.require_opposition:
            # Contact topology is learned from task response. No thumb/other
            # grouping contributes a target, bonus or gate in the endpoint task.
            opposition = torch.zeros_like(reach)
            support = (0.35 * physical["hand_support"]
                       + 0.3 * torch.minimum(physical["hand_support"], physical["unload"])
                       + 0.35 * bearing)
        affordance, affordance_valid = self.affordance_match(state, task, ids, geometry, local)
        progress = task[..., MARKS].sum(-1) / self.library.landmark_valid[ids].sum(-1).clamp_min(1)
        phi = (
            0.8 * reach
            + (0.7 * (0.6 * opposition + 0.4 * physical["opposed"]) if self.require_opposition else 0)
            + support
            + 0.35 * affordance
            + 1.2 * progress
            + 0.7 * smoothstep(task[..., FINAL_HOLD] / self.cfg.hold_seconds)
        )
        return phi, dict(
            reach=reach,
            opposition=opposition,
            bearing=bearing,
            affordance=affordance,
            affordance_valid=affordance_valid,
            support=support,
            path=progress,
            hold=task[..., FINAL_HOLD],
        )

    def cost(self, state, before, action, task, ids, geometry, info, local=None):
        local = self.geometry.local(state, geometry) if local is None else local
        _, distance = self.reach(state, geometry, local)
        affordance, affordance_valid = self.affordance_match(state, task, ids, geometry, local)
        ref = self.library.reference(ids, task)
        pos = (state[..., st.OP] - ref["position"]).square().sum(-1)
        angle = log(mul(conj(ref["quaternion"]), state[..., st.OQ]))
        rotation = 1 - torch.cos(angle.norm(dim=-1))
        path = pos / (pos + 0.03**2) + 0.25 * rotation
        b = self.bearing(info)
        elapsed = task[..., ELAPSED]
        schedule = task[..., LATCH]
        contact_stage = smoothstep(
            (elapsed + 0.10) / 0.35
        )
        drift = ((state[..., st.OP] - task[..., ANCHOR_P]).square().sum(-1) + 1e-8).sqrt()
        weight = info["weight"].clamp_min(0.01)
        loads = info["normal_load"]
        hand_load = loads[..., :6].sum(-1) / weight
        thumb_load = smoothstep((loads[..., 0] / weight - 0.02) / 0.10)
        other_load = smoothstep((loads[..., 1:5].sum(-1) / weight - 0.04) / 0.16)
        upward_impulse = info["impulse"][..., :6, 2].sum(-1) / (weight * self.cfg.dt)
        table_impulse = info["impulse"][..., 6, 2] / (weight * self.cfg.dt)
        load_cost = contact_stage * (
            0.08 * torch.relu(0.25 - hand_load)
            + (0.06 * (1 - thumb_load * other_load) if self.require_opposition else 0)
            + 0.06 * torch.relu(0.18 - upward_impulse)
            + 0.04 * torch.relu(table_impulse - 0.65)
        )
        affordance_cost = 0.12 * (1 - affordance) * affordance_valid
        reach_cost = 0.12 * distance / (distance + 0.06)
        raw = (
            0.03
            + reach_cost
            + affordance_cost
            + load_cost
            + 0.18 * schedule * (1 - b)
            + (0.015 + 0.14 * schedule) * path
            + 0.05 * task[..., LATCH] * (1 - b)
            + 0.03 * (action - before[..., st.PA]).square().mean(-1)
            + 0.1 * (1 - task[..., LATCH]) * smoothstep(drift / 0.08)
        )
        ordinary = 0.5 * self.cfg.dt * torch.tanh(raw / 0.5)
        peak = info.get("peak_load", info["normal_load"])[..., :6].amax(-1) / info[
            "weight"
        ].clamp_min(0.01)
        safety = (
            0.1 * torch.relu(peak - 3).square()
            + 10 * info["penetration"]
            + 0.05 * info.get("hand_table", torch.zeros_like(b)) / info["weight"].clamp_min(0.01)
        ) * self.cfg.dt
        return ordinary + safety, path, dict(
            reach_cost=reach_cost,
            affordance_score=affordance,
            affordance_valid=affordance_valid,
            affordance_cost=affordance_cost,
            hand_load_ratio=hand_load,
            upward_impulse_ratio=upward_impulse,
            table_impulse_ratio=table_impulse,
            prelift_load_cost=load_cost,
        )

    def transition(
        self,
        before,
        after,
        task,
        next_task,
        ids,
        geometry,
        previous_info,
        info,
        action,
        success=None,
        failed=None,
        imagined=False,
    ):
        local = self.geometry.local(after, geometry)
        old_phi, _ = self.potential(before, task, ids, geometry, previous_info)
        new_phi, terms = self.potential(after, next_task, ids, geometry, info, local)
        cost, path, cost_terms = self.cost(
            after, before, action, next_task, ids, geometry, info, local
        )
        if imagined:
            hs = smoothstep((next_task[..., FINAL_HOLD] - (self.cfg.hold_seconds - 0.04)) / 0.04)
            drop = (
                next_task[..., LATCH]
                * (1 - self.bearing(info))
                * smoothstep((0.006 - info["clearance"]) / 0.006)
            )
            hf = 0.1 * drop
            # A grasp or episode timeout ends the rollout but is not a failure: the
            # critic bootstraps it instead of being trained on -failure_cost. Only
            # an actual drop after a bearing latch is a failure hazard.
            timeout = task_timeouts(next_task, self.cfg) & (next_task[..., LATCH] > 0.5)
            hf = torch.where(timeout, 1 - hs, hf * (1 - hs))
        else:
            hs = success.to(after.dtype)
            hf = failed.to(after.dtype) * (1 - hs)
        alive = 1 - hs - hf
        shaping = self.cfg.gamma * alive * new_phi - old_phi
        value = -cost + hs * self.cfg.success_reward - hf * self.cfg.failure_cost + shaping
        terms.update(
            cost=cost,
            path_cost=path,
            potential=new_phi,
            shaping=shaping,
            reward=value,
            success_hazard=hs,
            failure_hazard=hf,
        )
        terms.update(cost_terms)
        return value, alive, terms


def task_timeouts(task, cfg):
    return ((task[..., ELAPSED] >= cfg.episode_seconds)
            | ((task[..., LATCH] < 0.5) & (task[..., ELAPSED] >= cfg.grasp_timeout))
            | (task[..., LOSS_TIME] >= cfg.bearing_loss_timeout))


class HardTaskMonitor:
    """Physical bearing starts a fixed-rate clock shared by training and evaluation."""

    def __init__(self, n, device, cfg, library, ids, initial, endpoint_progress=False):
        self.cfg, self.library, self.ids = cfg, library, ids
        self.endpoint_progress = endpoint_progress
        from .endpoint_task import initial_endpoint_task
        self.initial_task_fn = initial_endpoint_task if endpoint_progress else initial_task
        self.task = self.initial_task_fn(initial)
        self.steps = torch.zeros(n, device=device, dtype=torch.long)
        self.longest = torch.zeros_like(self.steps)
        self.hold = torch.zeros_like(self.steps)
        self.alignment = torch.zeros(n, device=device)
        self.clock = torch.zeros(n, device=device)
        self.next_mark = torch.zeros(n, device=device, dtype=torch.long)
        self.inliers = torch.zeros(n, device=device)
        self.path_samples = torch.zeros(n, device=device)
        self.success = torch.zeros(n, device=device, dtype=torch.bool)

    def snapshot(self, ids):
        return {"monitor_" + name: value[ids].clone() for name, value in vars(self).items()
                if torch.is_tensor(value) and name != "ids"}

    def restore(self, saved, ids):
        for name, value in vars(self).items():
            if torch.is_tensor(value) and name != "ids":
                value[ids] = saved["monitor_" + name]

    def reset(self, ids, clips, states):
        self.ids[ids] = clips
        self.task[ids] = self.initial_task_fn(states)
        for name in (
            "steps",
            "longest",
            "hold",
            "clock",
            "next_mark",
            "inliers",
            "path_samples",
            "success",
        ):
            getattr(self, name)[ids] = 0
        self.alignment[ids] = 0

    def update(self, state, info, elapsed, task=None):
        from .starts import bearing_certificate

        bearing = bearing_certificate(info, self.cfg.lift_clearance, self.cfg.max_slip,
                                      require_opposition=not self.endpoint_progress)
        first_bearing = (self.task[:, LATCH] < 0.5) & bearing
        self.alignment = torch.where(first_bearing, elapsed - self.cfg.dt, self.alignment)
        self.steps = torch.where(bearing, self.steps + 1, 0)
        self.longest = torch.maximum(self.longest, self.steps)
        previous_clock = self.task[:, TAU].clone()
        if task is not None:
            self.task = task.clone()
        elif self.endpoint_progress:
            from .endpoint_task import update_endpoint_task
            self.task = update_endpoint_task(state, self.task, bearing.to(state.dtype), self.library,
                                             self.ids, self.cfg.dt, self.cfg.certify_steps * self.cfg.dt)
        else:
            self.task = update_task(state, self.task, bearing.to(state.dtype), self.library, self.ids, self.cfg.dt)
        raw_clock = self.task[:, TAU]
        end_time = (self.library.lengths[self.ids] - 1) * self.cfg.dt
        self.clock = raw_clock.clamp_min(0).minimum(end_time)
        self.task[:, TAU] = self.clock
        ref = self.library.reference(self.ids, self.task)
        pe = (state[:, st.OP] - ref["position"]).norm(dim=-1)
        re = log(mul(conj(ref["quaternion"]), state[:, st.OQ])).norm(dim=-1)
        active = (self.task[:, LATCH] > 0.5) & (previous_clock < end_time)
        self.inliers += (active & bearing & (pe <= 0.03) & (re <= torch.pi / 9)).float()
        self.path_samples += active.float()
        landmarks = self.library.landmarks(self.ids, self.task)
        count = landmarks["valid"].sum(-1).long()
        if self.endpoint_progress:
            marks = self.task[:, MARKS]
            self.next_mark = (marks >= 1 - 1e-6).sum(-1).long()
        else:
            row = torch.arange(len(state), device=state.device)
            j = self.next_mark.minimum(count - 1)
            dp = (state[:, st.OP] - landmarks["position"][row, j]).norm(dim=-1)
            dq = log(mul(conj(landmarks["quaternion"][row, j]), state[:, st.OQ])).norm(dim=-1)
            hit = (
                bearing
                & (dp < 0.03)
                & (dq < torch.pi / 9)
                & (self.next_mark < count)
                & ((self.clock - landmarks["time"][row, j]).abs() <= 0.5)
                & (self.task[:, LATCH] > 0.5)
            )
            self.next_mark += hit.long()
        # Denominator includes the full expected path, including unexecuted suffix.
        expected = torch.floor(end_time / self.cfg.dt) + 1
        fraction = self.inliers / expected.clamp_min(1)
        at_end = (
            (raw_clock >= end_time)
            & (self.next_mark == count)
            & (fraction >= 0.9)
            & bearing
            & (pe < 0.02)
            & (re < torch.pi / 12)
        )
        self.hold = torch.where(at_end, self.hold + 1, 0)
        self.success |= self.hold * self.cfg.dt >= self.cfg.hold_seconds
        return dict(
            bearing=bearing,
            success=self.success,
            position_error=pe,
            rotation_error=re,
            path_inlier_fraction=fraction,
            path_coverage=(self.task[:, MARKS].sum(-1) / count if self.endpoint_progress else self.next_mark / count),
            clock=self.clock,
        )
