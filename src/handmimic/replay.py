"""Versioned simulator-only windows. Dynamic tasks and forces never cross reset boundaries."""

import torch
from .models import state as st
from .interaction import TASK_DIM, policy_features
from .schema import REPLAY_VERSION

# Every label is a per-control-step reduction of actual physical substeps.
FIELDS = dict(
    targets=(13,),
    contacts=(7,),
    normal_load=(7,),
    peak_load=(7,),
    impulse=(7, 3),
    angular_impulse=(7, 3),
    slip=(7,),
    normal_speed=(7,),
    opposed=(),
    clearance=(),
    hand_table=(),
    penetration=(),
    weight=(),
    reward=(),
    probe_type=(),
)


class BatchedReplay:
    def __init__(
        self,
        worlds,
        steps,
        device,
        task_dim=TASK_DIM,
        feature_fn=policy_features,
        stage_columns=(0, 1),
        version=REPLAY_VERSION,
    ):
        self.device = torch.device(device)
        self.version = version
        self.feature_fn = feature_fn
        self.stage_columns = stage_columns
        self.worlds, self.steps, self.clock = worlds, steps, 0
        shape = (steps, worlds)
        self.states = torch.empty(*shape, st.STATE_DIM, device=device)
        self.next_states = torch.empty_like(self.states)
        self.tasks = torch.empty(*shape, task_dim, device=device)
        self.next_tasks = torch.empty_like(self.tasks)
        self.actions = torch.empty(*shape, st.ACTION_DIM, device=device)
        self.labels = {k: torch.zeros(*shape, *v, device=device) for k, v in FIELDS.items()}
        self.failures = torch.empty(*shape, device=device, dtype=torch.bool)
        self.done = torch.empty_like(self.failures)
        self.clip = torch.empty(*shape, device=device, dtype=torch.long)
        self.frame = torch.empty_like(self.clip)
        self.episode = torch.empty_like(self.clip)
        self.stamp = torch.full_like(self.clip, -1)
        self.valid = torch.zeros(*shape, device=device, dtype=torch.bool)
        self.current_episode = torch.zeros(worlds, device=device, dtype=torch.long)
        self.context = torch.empty(worlds, st.CONTEXT_DIM, device=device)
        self.geometry = torch.empty(worlds, st.GEOMETRY_DIM, device=device)
        self.cache = {}
        self.rare_archive = {}
        self.archive_clock = {}

    @property
    def size(self):
        return int(self.valid.sum())

    def bind(self, ids, context, geometry):
        self.context[ids], self.geometry[ids] = context, geometry

    @torch.no_grad()
    def add_batch(
        self,
        ids,
        before,
        after,
        actions,
        failures,
        done,
        valid,
        info,
        clip,
        frame,
        task=None,
        next_task=None,
        reward=None,
    ):
        t = self.clock % self.steps
        # A reused ring row must not retain stale worlds from a previous bucket.
        if len(ids) != self.worlds and not bool((self.stamp[t] == self.clock).any()):
            self.valid[t] = False
        self.states[t, ids], self.next_states[t, ids] = before, after
        self.actions[t, ids], self.failures[t, ids] = actions, failures
        self.done[t, ids] = done
        self.tasks[t, ids] = task
        self.next_tasks[t, ids] = next_task
        for k in FIELDS:
            if k == "reward":
                value = reward
            else:
                value = info.get(k, torch.zeros_like(self.labels[k][t, ids]))
            self.labels[k][t, ids] = value
        self.clip[t, ids], self.frame[t, ids] = clip, frame
        self.episode[t, ids] = self.current_episode[ids]
        self.stamp[t, ids] = self.clock
        self.valid[t, ids] = valid & torch.isfinite(before).all(-1) & torch.isfinite(after).all(-1)
        self.current_episode[ids] += done.long()

    def advance(self):
        self.clock += 1
        self.cache.clear()

    @torch.no_grad()
    def sample(self, batch, window, device, history=1, validation=False, stratified=True):
        if torch.device(device) != self.device:
            raise ValueError("replay must be sampled on its own device")
        key = (window, validation)
        if key not in self.cache:
            ok = self.valid.clone()
            # Split by source clip, never by branch or physical world. A restored
            # snapshot inherits its original clip and cannot leak to WM holdout.
            holdout = self.clip % 5 == 0
            ok &= holdout if validation else ~holdout
            for j in range(1, window):
                ok &= torch.roll(self.valid, -j, 0)
                ok &= torch.roll(self.episode, -j, 0) == self.episode
                ok &= torch.roll(self.stamp, -j, 0) == self.stamp + j
                ok &= ~torch.roll(self.done, -(j - 1), 0)
            candidates = ok.nonzero()
            if not len(candidates):
                raise ValueError(f"no legal {window}-step windows for holdout={validation}")
            t, e = candidates.unbind(-1)
            m = self.tasks[t, e]
            contact_column, bearing_column = self.stage_columns
            stage = torch.where(
                m[:, bearing_column] > 0.35, 2, torch.where(m[:, contact_column] > 0.35, 1, 0)
            )
            boundary = torch.zeros_like(stage, dtype=torch.bool)
            if window > 1:
                end = self.next_tasks[(t + window - 1) % self.steps, e]
                boundary = ((m[:, contact_column] - 0.5) * (end[:, contact_column] - 0.5) < 0) | (
                    (m[:, bearing_column] - 0.35) * (end[:, bearing_column] - 0.35) < 0
                )
            load = self.labels["normal_load"][t, e]
            weight = self.labels["weight"][t, e].clamp_min(0.01)
            thumb = load[:, 0] > 0.02 * weight
            other = load[:, 1:5].amax(-1) > 0.02 * weight
            any_hand = load[:, :6].amax(-1) > 0.02 * weight
            opposed = thumb & other
            unloaded = load[:, 6] < 0.5 * weight
            lifted = self.labels["clearance"][t, e] > 0.006
            slipping = self.labels["slip"][t, e, :6].amax(-1) > 0.05
            probing = self.labels["probe_type"][t, e] > 0
            pools = [candidates[stage == k] for k in range(3)] + [
                candidates[boundary],
                candidates[any_hand & ~opposed],
                candidates[opposed],
                candidates[opposed & unloaded],
                candidates[opposed & lifted],
                candidates[any_hand & slipping],
                candidates[probing],
            ]
            self.cache[key] = (candidates, pools)
        candidates, pools = self.cache[key]
        selected = []
        if stratified:
            quota = max(1, batch // (2 * len(pools)))
            for pool in pools:
                if len(pool):
                    selected.append(pool[torch.randint(len(pool), (quota,), device=self.device)])
        left = batch - sum(len(x) for x in selected)
        selected.append(candidates[torch.randint(len(candidates), (left,), device=self.device)])
        t, e = torch.cat(selected).unbind(-1)
        tt = (t[None] + torch.arange(window, device=self.device)[:, None]) % self.steps
        data = dict(
            states=torch.cat((self.states[t, e][None], self.next_states[tt, e[None]])),
            tasks=torch.cat((self.tasks[t, e][None], self.next_tasks[tt, e[None]])),
            actions=self.actions[tt, e[None]],
            failures=self.failures[tt, e[None]],
            done=self.done[tt, e[None]],
            context=self.context[e],
            geometry=self.geometry[e],
            clip=self.clip[t, e],
            frame=self.frame[t, e],
        )
        data.update({k: value[tt, e[None]] for k, value in self.labels.items()})
        previous_t = (t - 1) % self.steps
        same_previous = (
            self.valid[previous_t, e]
            & (self.episode[previous_t, e] == self.episode[t, e])
            & (self.stamp[previous_t, e] == self.stamp[t, e] - 1)
        )
        data["previous_info"] = {}
        for name in ("normal_load", "impulse", "slip", "clearance", "weight"):
            value = self.labels[name][previous_t, e].clone()
            mask = same_previous.reshape(batch, *([1] * (value.ndim - 1)))
            data["previous_info"][name] = torch.where(mask, value, torch.zeros_like(value))
        data["previous_info"]["weight"] = self.context[e, 0] * 9.81
        # At a static reset all weight is initially on the table.
        data["previous_info"]["normal_load"][:, 6] = torch.where(
            same_previous,
            data["previous_info"]["normal_load"][:, 6],
            data["previous_info"]["weight"],
        )
        ht = (t[:, None] + torch.arange(1 - history, 1, device=self.device)[None]) % self.steps
        same = self.valid[ht, e[:, None]] & (
            self.episode[ht, e[:, None]] == self.episode[t, e, None]
        )
        same &= self.stamp[ht, e[:, None]] == self.stamp[t, e, None] + torch.arange(
            1 - history, 1, device=self.device
        )
        first = same.int().argmax(-1)
        ht = torch.where(same, ht, ht[torch.arange(batch, device=self.device), first, None])
        data["history"] = self.feature_fn(self.states[ht, e[:, None]], self.tasks[ht, e[:, None]])
        data["age"] = (self.clock - self.stamp[t, e]).to(data["states"].dtype)
        if not validation and stratified and batch >= 4:
            self._retain_and_mix(data, (window, history))
        return data

    def _retain_and_mix(self, data, key):
        """Keep valid rare windows beyond ring eviction, including provenance/history."""
        time_fields = {"states", "tasks", "actions", "failures", "done"} | set(FIELDS)
        rare = (data["opposed"].amax(0) > 0.1) | (
            data["tasks"][..., self.stage_columns[1]].amax(0) > 0.5
        )
        rare |= (data["normal_load"][..., :5].amax((0, 2)) > 0.05 * data["weight"][0]) & (
            data["slip"][..., :5].amax((0, 2)) > 0.05
        )
        indices = rare.nonzero().flatten()[:16]

        def selected(source, rows):
            return {
                name: (
                    {k: v[rows].clone() for k, v in value.items()}
                    if isinstance(value, dict)
                    else value[:, rows].clone()
                    if name in time_fields
                    else value[rows].clone()
                )
                for name, value in source.items()
            }

        if len(indices) and self.archive_clock.get(key) != self.clock:
            fresh = selected(data, indices)
            archive = self.rare_archive.get(key)
            if archive is None:
                self.rare_archive[key] = fresh
            else:
                count = len(archive["clip"])
                # The first 64 rare windows remain locked; later windows rotate.
                rows = (
                    torch.randperm(max(1, count - 64), device=self.device)[: len(indices)] + 64
                    if count >= 256
                    else torch.arange(count, count + len(indices), device=self.device)
                )
                for name, value in archive.items():
                    dim = 1 if name in time_fields else 0
                    if isinstance(value, dict):
                        for k, v in value.items():
                            if count < 256:
                                value[k] = torch.cat((v, fresh[name][k]), 0)
                            else:
                                v[rows] = fresh[name][k][: len(rows)]
                    elif count < 256:
                        archive[name] = torch.cat((value, fresh[name]), dim)
                    elif dim == 1:
                        value[:, rows] = fresh[name][:, : len(rows)]
                    else:
                        value[rows] = fresh[name][: len(rows)]
            self.archive_clock[key] = self.clock
        archive = self.rare_archive.get(key)
        if archive is None:
            return
        n = len(data["clip"]) // 4
        rows = torch.randint(len(archive["clip"]), (n,), device=self.device)
        saved = selected(archive, rows)
        for name, value in data.items():
            if isinstance(value, dict):
                for k, v in value.items():
                    v[:n] = saved[name][k]
            elif name in time_fields:
                value[:, :n] = saved[name]
            else:
                value[:n] = saved[name]


class ValidationReplay:
    def __init__(self, replay):
        self.replay = replay

    def sample(self, *args, **kwargs):
        return self.replay.sample(*args, **kwargs, validation=True)
