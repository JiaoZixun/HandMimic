"""Read only raw retarget poses; reconstruct their missing kinematic derivatives."""

from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from ..rotations import apply, conj, log, mul, normalize
from .core import Kinematics, goal_features


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def derivatives(poses, dt):
    s = torch.tensor(poses[:, :37].copy(), dtype=torch.float32)
    if len(s) < 3 or not torch.isfinite(s).all():
        raise ValueError("reference needs at least three finite poses")
    if (s[:, 3:7].norm(dim=-1) - 1).abs().max() > 1e-3:
        raise ValueError("reference quaternions must be unit length")
    s[:, 3:7] = normalize(s[:, 3:7])
    for sl, vel in ((slice(0, 3), slice(19, 22)), (slice(7, 19), slice(25, 37))):
        s[:, vel] = torch.from_numpy(np.gradient(s[:, sl].numpy(), dt, axis=0, edge_order=2))
    prev = torch.arange(len(s)).sub(1).clamp_min(0)
    nxt = torch.arange(len(s)).add(1).clamp_max(len(s) - 1)
    world_omega = log(mul(s[nxt, 3:7], conj(s[prev, 3:7]))) / ((nxt - prev) * dt)[:, None]
    s[:, 22:25] = apply(conj(s[:, 3:7]), world_omega)
    return s


class Library:
    def __init__(self, cfg, split, device=None):
        self.device = torch.device(device or cfg.device)
        self.split = split
        manifest = json.loads(Path(cfg.manifest).read_text())
        if manifest["object_id"] != cfg.object_id:
            raise ValueError("manifest object mismatch")
        groups = [set(v) for v in manifest["splits"].values()]
        if any(groups[i] & groups[j] for i in range(len(groups)) for j in range(i)):
            raise ValueError("split leakage in manifest")
        self.sources = manifest["splits"][split]
        chunks, starts, lengths, provenance = [], [], [], []
        n = 0
        for name in self.sources:
            path = Path(cfg.cache) / split / (name.replace("/", "__") + ".npz")
            with np.load(path, allow_pickle=False) as d:
                if int(d["object_id"]) != cfg.object_id or str(d["source"]) != name:
                    raise ValueError(f"source/object mismatch: {path}")
                if abs(float(d["dt"]) - cfg.dt) > 1e-7:
                    raise ValueError(f"control rate mismatch: {path}")
                raw = d["raw_states"]  # explicitly reject approach/affordance derived goals
                chunks.append(derivatives(raw, cfg.dt))
                provenance.append(
                    dict(
                        source=name,
                        path=str(path),
                        sha256=sha256(path),
                        source_start=int(d["source_start"]),
                        frames=len(raw),
                    )
                )
                starts.append(n)
                lengths.append(len(raw))
                n += len(raw)
        if not chunks:
            raise ValueError(f"empty {split} split")
        self.provenance = provenance
        self.states = torch.cat(chunks).to(self.device)
        self.starts = torch.tensor(starts, device=self.device)
        self.lengths = torch.tensor(lengths, device=self.device)
        self.clip = torch.repeat_interleave(
            torch.arange(len(chunks), device=self.device), self.lengths
        )
        self.last = (self.starts + self.lengths - 1)[self.clip]
        self.goals = goal_features(self.states)
        self.fk = Kinematics()
        with torch.no_grad():
            self.bodies = self.fk(self.states)
        # 1-second bins, including a short final bin per clip.
        bins = [
            (ci, start + k, min(start + k + 50, start + length))
            for ci, (start, length) in enumerate(zip(starts, lengths))
            for k in range(0, length, 50)
        ]
        self.bin_clip, self.bin_start, self.bin_end = (
            torch.tensor(v, device=self.device) for v in zip(*bins)
        )
        self.frame_bin = torch.cat(
            [
                torch.full((end - start,), i, device=self.device, dtype=torch.long)
                for i, (_, start, end) in enumerate(bins)
            ]
        )
        self.num_bins = len(bins)

    def window(self, frames, future):
        idx = torch.minimum(
            frames[..., None] + torch.arange(future, device=self.device),
            self.last[frames][..., None],
        )
        return self.goals[idx].flatten(-2)

    def ref_bodies(self, frames):
        return tuple(x[frames] for x in self.bodies)


class ReturnSampler:
    """D.1 mixture; public reproduction's horizon normalization and count warmstart."""

    def __init__(self, lib, gamma=0.99):
        self.lib, self.gamma = lib, gamma
        self.gmax = 0.1 / (1 - gamma)
        self.returns = torch.full((lib.num_bins,), self.gmax, device=lib.device)
        self.memory = torch.full_like(self.returns, 1 / lib.num_bins)
        self.visits = torch.zeros_like(self.returns)

    def sample(self, n):
        hard = torch.softmax(-25 * self.returns / self.gmax, 0)
        self.memory.lerp_(hard, 0.01)
        probs = 0.5 / self.lib.num_bins + 0.4 * hard + 0.1 * self.memory / self.memory.sum()
        b = torch.multinomial(probs, n, replacement=True)
        f = (
            self.lib.bin_start[b]
            + (
                torch.rand(n, device=b.device) * (self.lib.bin_end[b] - self.lib.bin_start[b])
            ).long()
        )
        return torch.minimum(f, self.lib.last[f] - 2).maximum(self.lib.starts[self.lib.clip[f]])

    @torch.no_grad()
    def update(self, frames, rewards, lengths, terminated, clip_end):
        # Dense episode arrays [env,time], excluding pads from the statistics.
        T = int(lengths.max())
        steps = torch.arange(T, device=frames.device)[None]
        valid = steps < lengths[:, None]
        r = rewards[:, :T].double() * valid
        gp = self.gamma ** steps.double()
        rtg = torch.flip(torch.cumsum(torch.flip(r * gp, [1]), 1), [1]) / gp
        truncated = ~terminated & ~clip_end
        left = lengths[:, None] - steps
        valid &= ~(truncated[:, None] & (left < 100))
        f = frames[:, :T]
        k = torch.where(
            terminated[:, None] & ~clip_end[:, None], self.lib.last[f] - f + 2, left.clamp_min(1)
        )
        achievable = 0.1 * (1 - self.gamma ** k.double()) / (1 - self.gamma)
        rtg = (rtg * self.gmax / achievable).float()
        b, g = self.lib.frame_bin[f][valid], rtg[valid]
        sums = torch.zeros_like(self.returns).index_add_(0, b, g)
        count = torch.zeros_like(self.returns).index_add_(0, b, torch.ones_like(g))
        touched = count > 0
        alpha = (1 / (self.visits[touched] + 1)).clamp_min(0.05)
        self.returns[touched] = self.returns[touched].lerp(sums[touched] / count[touched], alpha)
        self.visits[touched] += 1

    def state_dict(self):
        return {k: getattr(self, k).clone() for k in ("returns", "memory", "visits")}

    def load_state_dict(self, data):
        for k, v in data.items():
            getattr(self, k).copy_(v)
