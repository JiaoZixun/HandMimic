"""Reference lookup, object-conditioned goals, and difficulty-aware clip sampling."""

from pathlib import Path
import torch
import numpy as np
from ..models import state as st
from ..rotations import apply, conj, log, mul, rot6d


class MotionLibrary:
    def __init__(self, cache, split="train", object_id=None, device="cpu"):
        self.device = torch.device(device)
        self.clips = []
        self.paths = []
        for p in sorted((Path(cache) / split).glob("*.npz")):
            with np.load(p) as d:
                if object_id is not None and int(d["object_id"]) != object_id:
                    continue
                if int(d["version"]) != 1:
                    raise ValueError(f"unsupported reference version: {p}")
                clip = {
                    k: torch.tensor(d[k], device=device)
                    for k in ("states", "anchors", "contacts", "phase", "clearance")
                }
                clip["object_id"] = int(d["object_id"])
                clip["dt"] = float(d["dt"])
            self.clips.append(clip)
            self.paths.append(str(p))
        if not self.clips:
            raise ValueError(
                f"no prepared {split} clips in {cache} for object {object_id}; run hm prepare"
            )
        self.lengths = torch.tensor([len(c["states"]) for c in self.clips], device=device)
        self.max_len = int(self.lengths.max())
        self.data = {
            k: torch.stack(
                [
                    torch.cat((c[k], c[k][-1:].expand(self.max_len - len(c[k]), *c[k].shape[1:])))
                    for c in self.clips
                ]
            )
            for k in ("states", "anchors", "contacts", "phase", "clearance")
        }
        self.score = torch.full((len(self.clips),), 0.5, device=device)
        self.count = torch.zeros(len(self.clips), device=device)
        self.object_ids = {c["object_id"] for c in self.clips}

    def at(self, ids, frames):
        k = frames.clamp_min(0).minimum(self.lengths[ids] - 1)
        return {name: x[ids, k] for name, x in self.data.items()}

    def sample(self, n, object_id=None):
        weights = 0.5 / len(self.clips) + 0.5 * torch.softmax(-5 * self.score, 0)
        if object_id is not None:
            mask = torch.tensor(
                [c["object_id"] == object_id for c in self.clips], device=self.device
            )
            weights = weights * mask
        return torch.multinomial(weights, n, replacement=True)

    def update_score(self, ids, values):
        for i in ids.unique():
            v = values[ids == i].mean().detach().clamp(0, 1)
            alpha = max(0.05, 1 / (float(self.count[i]) + 1))
            self.score[i].lerp_(v, alpha)
            self.count[i] += 1


def goal_features(s, reference):
    r = reference["states"]
    qi = conj(s[..., st.WQ])
    return torch.cat(
        (
            apply(qi, r[..., st.WP] - s[..., st.WP]),
            rot6d(mul(qi, r[..., st.WQ])),
            r[..., st.Q][..., st.DRIVES.to(s.device)],
            apply(qi, r[..., st.OP] - s[..., st.WP]),
            rot6d(mul(qi, r[..., st.OQ])),
            reference["contacts"],
            reference["phase"],
        ),
        -1,
    )


def future_goals(lib, s, ids, frames, n):
    offsets = torch.arange(n, device=s.device)
    refs = lib.at(ids[:, None].expand(-1, n), frames[:, None] + offsets)
    return goal_features(s[:, None].expand(-1, n, -1), refs)


def reference_action(s, ref):
    """Bounded feed-forward IK tracking, with a learned correction added by the actor."""
    r = ref["states"]
    pos = (r[..., st.WP] - s[..., st.TP]) / 0.01
    rot = log(mul(conj(s[..., st.TQ]), r[..., st.WQ])) / 0.08
    hi = torch.tensor([1.308, 0.5997, 1.47, 1.47, 1.47, 1.47], device=s.device)
    fingers = 2 * r[..., st.Q][..., st.DRIVES.to(s.device)] / hi - 1
    return torch.cat((pos, rot, fingers), -1).clamp(-1, 1)
