"""Simulator-only G/C dynamic starts. C remains empty until real sustained bearing."""

import torch


class SnapshotBank:
    def __init__(self, capacity=2048):
        self.capacity = capacity
        self.data = None
        self.clock = 0

    def __len__(self):
        return min(self.clock, self.capacity)

    @torch.no_grad()
    def add(self, env, ids, clip, frame, task, history, stage, probe_type=None, extra=None):
        if not len(ids):
            return
        snap = env.snapshot(ids)
        snap.update(
            clip=clip[ids],
            frame=frame[ids],
            task=task[ids],
            history=history[ids],
            stage=torch.full_like(ids, stage),
            probe_type=torch.zeros_like(ids) if probe_type is None else probe_type[ids],
        )
        if extra:
            snap.update(extra)
        if self.data is None:
            self.data = {
                k: torch.empty(self.capacity, *v.shape[1:], device=v.device, dtype=v.dtype)
                for k, v in snap.items()
            }
        rows = (torch.arange(len(ids), device=ids.device) + self.clock) % self.capacity
        for k, v in snap.items():
            self.data[k][rows] = v
        self.clock += len(ids)

    @torch.no_grad()
    def sample(self, n, stage=None, time_column=None):
        if not len(self):
            return None
        rows = torch.arange(len(self), device=self.data["clip"].device)
        if stage is not None:
            rows = rows[self.data["stage"][: len(self)] == stage]
        if not len(rows):
            return None
        if time_column is not None:
            # Equal weight to available source/stage/0.25 s bins, rather than dwell time.
            keys = torch.stack((self.data["clip"][rows], self.data["stage"][rows],
                                (self.data["task"][rows, time_column] / 0.25).long()), -1)
            _, inverse, count = torch.unique(keys, dim=0, return_inverse=True, return_counts=True)
            weights = 1 / count[inverse].float()
            chosen = rows[torch.multinomial(weights, n, replacement=True)]
        else:
            chosen = rows[torch.randint(len(rows), (n,), device=rows.device)]
        return {k: v[chosen].clone() for k, v in self.data.items()}


def bearing_certificate(info, minimum_clearance=0.012, max_slip=0.05, require_opposition=True):
    """Hard thresholds are confined to certification/evaluation, never BPTT weights."""
    weight = info["weight"].clamp_min(0.01)
    hand = info["impulse"][..., :6, 2].sum(-1)
    table = info["impulse"][..., 6, 2]
    dt = info.get("dt", 0.02)
    loaded = info["normal_load"]
    opposing = (loaded[..., 0] > 0.05 * weight) & (loaded[..., 1:5].amax(-1) > 0.05 * weight)
    active = (loaded[..., :6] > 0.02 * weight[..., None]).float()
    slip = (info["slip"][..., :6] * active).sum(-1) / active.sum(-1).clamp_min(1)
    contact = ((info["opposed"] > 0.5) & opposing) if require_opposition else active.any(-1)
    return (
        contact
        & (hand > 0.45 * weight * dt)
        & (table < 0.15 * weight * dt)
        & (info["clearance"] > minimum_clearance)
        & (slip < max_slip)
    )
