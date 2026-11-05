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
)


class BatchedReplay:
    def __init__(self, worlds, steps, device):
        self.device = torch.device(device)
        self.version = REPLAY_VERSION
        self.worlds, self.steps, self.clock = worlds, steps, 0
        shape = (steps, worlds)
        self.states = torch.empty(*shape, st.STATE_DIM, device=device)
        self.next_states = torch.empty_like(self.states)
        self.tasks = torch.empty(*shape, TASK_DIM, device=device)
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
                value = info[k]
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
            stage = torch.where(m[:, 1] > 0.35, 2, torch.where(m[:, 0] > 0.35, 1, 0))
            boundary = torch.zeros_like(stage, dtype=torch.bool)
            if window > 1:
                end = self.next_tasks[(t + window - 1) % self.steps, e]
                boundary = ((m[:, 0] - 0.5) * (end[:, 0] - 0.5) < 0) | (
                    (m[:, 1] - 0.35) * (end[:, 1] - 0.35) < 0
                )
            pools = [candidates[stage == k] for k in range(3)] + [candidates[boundary]]
            self.cache[key] = (candidates, pools)
        candidates, pools = self.cache[key]
        selected = []
        if stratified:
            for pool in pools:
                if len(pool):
                    selected.append(
                        pool[torch.randint(len(pool), (batch // 6,), device=self.device)]
                    )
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
        ht = (t[:, None] + torch.arange(1 - history, 1, device=self.device)[None]) % self.steps
        same = self.valid[ht, e[:, None]] & (
            self.episode[ht, e[:, None]] == self.episode[t, e, None]
        )
        same &= self.stamp[ht, e[:, None]] == self.stamp[t, e, None] + torch.arange(
            1 - history, 1, device=self.device
        )
        first = same.int().argmax(-1)
        ht = torch.where(same, ht, ht[torch.arange(batch, device=self.device), first, None])
        data["history"] = policy_features(self.states[ht, e[:, None]], self.tasks[ht, e[:, None]])
        return data


class ValidationReplay:
    def __init__(self, replay):
        self.replay = replay

    def sample(self, *args, **kwargs):
        return self.replay.sample(*args, **kwargs, validation=True)
