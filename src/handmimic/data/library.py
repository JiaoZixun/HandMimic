"""C1 reference lookup; physical task progress is independent of demonstration time."""

from pathlib import Path
import torch
import numpy as np
from ..models import state as st
from ..rotations import apply, conj, log, mul, rot6d, normalize
from ..schema import CACHE_VERSION
from ..interaction import B, TAU, ELAPSED, stage_weights

GOAL_PARTS = (3, 6, 6, 3, 6, 15, 15, 5, 5, 4, 1, 3, 1)
GOAL_DIM = sum(GOAL_PARTS)


class MotionLibrary:
    fields = (
        "states",
        "approach_states",
        "anchors",
        "contacts",
        "phase",
        "clearance",
        "hint_confidence",
        "hint_normals",
        "approach_confidence",
        "swept_clearance",
        "intent_anchor",
        "intent_normal",
        "intent_radius",
        "intent_confidence",
        "intent_phase",
        "intent_opposition",
        "intent_patch",
    )

    def __init__(self, cache, split="train", object_id=None, device="cpu", correct_approach=True):
        self.device = torch.device(device)
        self.correct_approach = correct_approach
        self.clips, self.paths = [], []
        for p in sorted((Path(cache) / split).glob("*.npz")):
            with np.load(p) as d:
                if object_id is not None and int(d["object_id"]) != object_id:
                    continue
                if int(d["version"]) != CACHE_VERSION or int(d.get("derived_revision", 0)) != 3:
                    raise ValueError(f"v3 contact-intent references required: {p}; run hm prepare")
                clip = {
                    k: torch.tensor(d[k], device=device, dtype=torch.float32) for k in self.fields
                }
                for field in ("states", "approach_states"):
                    # Align quaternion hemispheres once, not with an argmin in imagination.
                    for sl in (st.WQ, st.OQ, st.TQ):
                        q = clip[field][:, sl]
                        sign = torch.where((q[1:] * q[:-1]).sum(-1) < 0, -1.0, 1.0)
                        q[1:] *= sign.cumprod(0)[:, None]
                clip.update(
                    object_id=int(d["object_id"]),
                    dt=float(d["dt"]),
                    grasp_frame=int(d["grasp_frame"]),
                    effect_end=int(d["effect_end"]),
                    approach_end=int(d["valid_approach_end"]),
                )
            self.clips.append(clip)
            self.paths.append(str(p))
        if not self.clips:
            raise ValueError(f"no prepared {split} clips in {cache}; run hm prepare")
        self.lengths = torch.tensor([len(c["states"]) for c in self.clips], device=device)
        self.grasp_frames = torch.tensor([c["grasp_frame"] for c in self.clips], device=device)
        self.approach_lengths = torch.tensor(
            [len(c["approach_states"]) for c in self.clips], device=device
        )
        self.field_lengths = {
            k: torch.tensor([len(c[k]) for c in self.clips], device=device) for k in self.fields
        }
        self.max_len = max(len(c[k]) for c in self.clips for k in self.fields)
        self.data = {
            k: torch.stack(
                [
                    torch.cat((c[k], c[k][-1:].expand(self.max_len - len(c[k]), *c[k].shape[1:])))
                    for c in self.clips
                ]
            )
            for k in self.fields
        }
        self.score = torch.full((len(self.clips),), 0.5, device=device)
        self.count = torch.zeros(len(self.clips), device=device)
        self.object_ids = {c["object_id"] for c in self.clips}

    def at(self, ids, frames, names=None):
        """Hermite interpolation with zero endpoint slope. Float clock retains gradients."""
        out = {}
        for name, x in self.data.items():
            if names is not None and name not in names:
                continue
            lengths = self.field_lengths[name]
            time = frames.float().clamp_min(0).minimum((lengths[ids] - 1).float())
            k = time.floor().long()
            u = time - k
            prev = (k - 1).clamp_min(0)
            nxt = (k + 1).minimum(lengths[ids] - 1)
            after = (k + 2).minimum(lengths[ids] - 1)
            p0, p1 = x[ids, k], x[ids, nxt]
            v0 = (p1 - x[ids, prev]) * 0.5
            v1 = (x[ids, after] - p0) * 0.5
            shape = (*u.shape, *([1] * (p0.ndim - u.ndim)))
            t = u.reshape(shape)
            v0 = v0 * ((k > 0) & (k < lengths[ids] - 1)).reshape(shape)
            v1 = v1 * (nxt < lengths[ids] - 1).reshape(shape)
            if name not in ("states", "approach_states", "anchors"):
                result = p0 + (p1 - p0) * t
            else:
                result = (
                    (2 * t**3 - 3 * t**2 + 1) * p0
                    + (t**3 - 2 * t**2 + t) * v0
                    + (-2 * t**3 + 3 * t**2) * p1
                    + (t**3 - t**2) * v1
                )
            if name in ("states", "approach_states"):
                parts = []
                start = 0
                for sl in (st.WQ, st.OQ, st.TQ):
                    parts.extend((result[..., start : sl.start], normalize(result[..., sl])))
                    start = sl.stop
                parts.append(result[..., start:])
                result = torch.cat(parts, -1)
            out[name] = result
        return out

    def reference(self, ids, memory, offset=0):
        approach = self.at(
            ids, memory[..., ELAPSED] + offset, ("approach_states", "approach_confidence", "states")
        )
        effect = self.at(
            ids,
            memory[..., TAU] + offset * memory[..., B],
            ("states", "intent_anchor", "intent_normal", "intent_radius",
             "intent_confidence", "intent_phase", "intent_opposition", "intent_patch"),
        )
        r = effect["states"]
        a = approach["approach_states"]
        if not self.correct_approach:
            a = approach["states"]
        # Fixed world calibration and original object trajectory; no hand-relative goal drift.
        effect["states"] = torch.cat((a[..., :37], r[..., 37:50], a[..., 50:]), -1)
        effect["approach_confidence"] = approach["approach_confidence"]
        effect["stage"] = stage_weights(memory)
        effect["progress"] = memory[..., TAU] / (self.lengths[ids] - 1).float()
        effect["grasp_frame"] = self.grasp_frames[ids]
        effect["end_frame"] = self.lengths[ids] - 1
        effect["initial_object"] = memory[..., 5:8]
        return effect

    def sample(self, n, object_id=None):
        weights = 0.5 / len(self.clips) + 0.5 * torch.softmax(-5 * self.score, 0)
        if object_id is not None:
            weights *= torch.tensor(
                [c["object_id"] == object_id for c in self.clips], device=self.device
            )
        return torch.multinomial(weights, n, replacement=True)

    def update_score(self, ids, values):
        for i in ids.unique():
            v = values[ids == i].mean().detach().clamp(0, 1)
            self.score[i].lerp_(v, max(0.05, 1 / (float(self.count[i]) + 1)))
            self.count[i] += 1


def goal_features(s, reference):
    r = reference["states"]
    qi = conj(s[..., st.WQ])
    approach = reference["stage"][..., 0:1]
    return torch.cat(
        (
            approach * apply(qi, r[..., st.WP] - s[..., st.WP]),
            approach * rot6d(mul(qi, r[..., st.WQ])),
            approach * r[..., st.Q][..., st.DRIVES.to(s.device)],
            apply(qi, r[..., st.OP] - s[..., st.WP]),
            rot6d(mul(qi, r[..., st.OQ])),
            reference["intent_anchor"].flatten(-2),
            reference["intent_normal"].flatten(-2),
            reference["intent_radius"],
            reference["intent_confidence"],
            reference["intent_phase"],
            reference["intent_opposition"][..., None],
            reference["stage"],
            reference["approach_confidence"][..., None],
        ),
        -1,
    )


def future_goals(lib, s, ids, memory, n):
    offset = torch.arange(1, n + 1, device=s.device)
    refs = lib.reference(ids[:, None].expand(-1, n), memory[:, None].expand(-1, n, -1), offset)
    return goal_features(s[:, None].expand(-1, n, -1), refs)


def reference_action(s, ref):
    """Only a trusted wrist approach; fingers always have independent Actor targets."""
    r = ref["states"]
    pos = (r[..., st.WP] - s[..., st.TP]) / 0.01
    rot = log(mul(conj(s[..., st.TQ]), r[..., st.WQ])) / 0.08
    return torch.cat((pos, rot), -1)
