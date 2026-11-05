"""Simulator-only contiguous windows; reset boundaries and invalid steps cannot leak."""

from collections import deque
import random
import torch


class Replay:
    def __init__(self, capacity=200000, seed=0):
        self.capacity = capacity
        self.segments = deque()
        self.size = 0
        self.rng = random.Random(seed)

    def add(self, states, actions, failures, clip, frame, context, geometry, contacts=None):
        """[T+1,S], [T,A]. The caller cuts segments at every reset/invalid transition."""
        if not len(actions):
            return
        if not torch.isfinite(states).all():
            raise ValueError("nonfinite simulator state cannot enter WM replay")
        segment = dict(
            states=states.detach().cpu(),
            actions=actions.detach().cpu(),
            failures=failures.detach().cpu(),
            clip=int(clip),
            frame=int(frame),
            context=context.detach().cpu(),
            geometry=geometry.detach().cpu(),
            contacts=contacts.detach().cpu()
            if contacts is not None
            else torch.zeros(len(actions), 5),
        )
        self.segments.append(segment)
        self.size += len(actions)
        while self.size > self.capacity and len(self.segments) > 1:
            self.size -= len(self.segments.popleft()["actions"])

    def sample(self, batch, window, device, history=1):
        valid = [s for s in self.segments if len(s["actions"]) >= window]
        if not valid:
            raise ValueError(f"no contiguous simulator windows of length {window}")
        # Weight by legal start positions rather than over-sampling short episodes.
        chosen = self.rng.choices(
            valid, weights=[len(s["actions"]) - window + 1 for s in valid], k=batch
        )
        starts = [self.rng.randrange(len(s["actions"]) - window + 1) for s in chosen]
        data = {
            k: torch.stack(
                [s[k][t : t + window + int(k == "states")] for s, t in zip(chosen, starts)], 1
            ).to(device)
            for k in ("states", "actions", "failures", "contacts")
        }
        data.update(
            {k: torch.stack([s[k] for s in chosen]).to(device) for k in ("context", "geometry")}
        )
        data["clip"] = torch.tensor([s["clip"] for s in chosen], device=device)
        data["frame"] = torch.tensor(
            [s["frame"] + t for s, t in zip(chosen, starts)], device=device
        )
        from .models import state as st

        data["history"] = st.features(
            torch.stack(
                [
                    s["states"][[max(0, t - j) for j in reversed(range(history))]]
                    for s, t in zip(chosen, starts)
                ]
            ).to(device)
        )
        return data

    def state_dict(self):
        return dict(segments=list(self.segments), size=self.size, rng=self.rng.getstate())

    def load_state_dict(self, d):
        self.segments = deque(d["segments"])
        self.size = d["size"]
        self.rng.setstate(d["rng"])


class BatchedReplay:
    """Device-resident [time, environment] ring; holdout environments never train WM.

    Before/after are stored separately so the final valid failed transition remains
    sampleable without borrowing a reset state. Episode IDs and absolute stamps
    reject reset boundaries and circular-buffer overwrite boundaries.
    """

    def __init__(self, worlds, steps, device):
        from .models import state as st

        self.device = torch.device(device)
        self.worlds, self.steps, self.clock = worlds, steps, 0
        shape = (steps, worlds)
        self.states = torch.empty(*shape, st.STATE_DIM, device=device)
        self.next_states = torch.empty_like(self.states)
        self.actions = torch.empty(*shape, st.ACTION_DIM, device=device)
        self.failures = torch.empty(*shape, device=device, dtype=torch.bool)
        self.contacts = torch.empty(*shape, 5, device=device)
        self.clip = torch.empty(*shape, device=device, dtype=torch.long)
        self.frame = torch.empty_like(self.clip)
        self.episode = torch.empty_like(self.clip)
        self.stamp = torch.full_like(self.clip, -1)
        self.valid = torch.zeros(*shape, device=device, dtype=torch.bool)
        self.current_episode = torch.zeros(worlds, device=device, dtype=torch.long)
        self.context = torch.empty(worlds, st.CONTEXT_DIM, device=device)
        self.geometry = torch.empty(worlds, st.GEOMETRY_DIM, device=device)
        self.holdout = torch.arange(worlds, device=device) % 10 == 0
        self.train_ids = (~self.holdout).nonzero().flatten()
        self.val_ids = self.holdout.nonzero().flatten()
        self.cache = {}

    @property
    def size(self):
        return min(self.clock, self.steps) * self.worlds

    def bind(self, ids, context, geometry):
        self.context[ids], self.geometry[ids] = context, geometry

    @torch.no_grad()
    def add_batch(self, ids, before, after, actions, failures, done, valid, contacts, clip, frame):
        t = self.clock % self.steps
        self.states[t, ids], self.next_states[t, ids] = before, after
        self.actions[t, ids], self.failures[t, ids] = actions, failures
        self.contacts[t, ids] = contacts
        self.clip[t, ids], self.frame[t, ids] = clip, frame
        self.episode[t, ids] = self.current_episode[ids]
        self.stamp[t, ids] = self.clock
        self.valid[t, ids] = valid & torch.isfinite(before).all(-1) & torch.isfinite(after).all(-1)
        self.current_episode[ids] += done.long()

    def advance(self):
        self.clock += 1
        self.cache.clear()

    @torch.no_grad()
    def sample(self, batch, window, device, history=1, validation=False):
        from .models import state as st

        if torch.device(device) != self.device:
            raise ValueError("GPU replay must be sampled on its own device")
        if self.clock < window:
            raise ValueError("not enough simulator steps")
        key = (window, validation)
        if key not in self.cache:
            ids = self.val_ids if validation else self.train_ids
            # Compute once per collection/update, then reuse for all gradient batches.
            ok = self.valid[:, ids].clone()
            ep = self.episode[:, ids]
            stamp = self.stamp[:, ids]
            for j in range(1, window):
                ok &= torch.roll(self.valid[:, ids], -j, 0)
                ok &= torch.roll(ep, -j, 0) == ep
                ok &= torch.roll(stamp, -j, 0) == stamp + j
            candidates = ok.nonzero()
            if not len(candidates):
                raise ValueError(f"no legal simulator windows of length {window}")
            self.cache[key] = (ids, candidates)
        ids, candidates = self.cache[key]
        rows = candidates[torch.randint(len(candidates), (batch,), device=self.device)]
        t, e = rows[:, 0], ids[rows[:, 1]]
        tt = (t[None] + torch.arange(window, device=self.device)[:, None]) % self.steps
        ss = self.states[t, e][None]
        data = dict(
            states=torch.cat((ss, self.next_states[tt, e[None]])),
            actions=self.actions[tt, e[None]],
            failures=self.failures[tt, e[None]],
            contacts=self.contacts[tt, e[None]],
            context=self.context[e],
            geometry=self.geometry[e],
            clip=self.clip[t, e],
            frame=self.frame[t, e],
        )
        ht = (t[:, None] + torch.arange(1 - history, 1, device=self.device)[None]) % self.steps
        same = self.valid[ht, e[:, None]] & (
            self.episode[ht, e[:, None]] == self.episode[t, e, None]
        )
        expected = self.stamp[t, e, None] + torch.arange(1 - history, 1, device=self.device)[None]
        same &= self.stamp[ht, e[:, None]] == expected
        first = same.int().argmax(-1)
        ht = torch.where(same, ht, ht[torch.arange(batch, device=self.device), first, None])
        data["history"] = st.features(self.states[ht, e[:, None]])
        return data


class ValidationReplay:
    def __init__(self, replay):
        self.replay = replay

    def sample(self, *args, **kwargs):
        return self.replay.sample(*args, **kwargs, validation=True)
