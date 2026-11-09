"""Inspect the raw hand/object cache without treating reference poses as physics resets."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def _first_sustained(mask, steps, start=0):
    if len(mask) < steps:
        return None
    window_counts = np.convolve(
        mask.astype(np.int64), np.ones(steps, dtype=np.int64), mode="valid"
    )
    hits = np.flatnonzero(window_counts == steps)
    hits = hits[hits >= start]
    return int(hits[0]) if len(hits) else None


def _object_relative_wrist(states):
    # Inverse object rotation applied to the wrist offset. Use only the direction
    # as a prior, since the raw hand and collision object can interpenetrate.
    q = states[:, 40:44]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    offset = states[:, :3] - states[:, 37:40]
    axis = -q[:, 1:]
    cross = np.cross(axis, offset)
    local = offset + 2 * (q[:, :1] * cross + np.cross(axis, cross))
    norm = np.linalg.norm(local, axis=-1, keepdims=True)
    return local / np.maximum(norm, 1e-8)


def phase_priors(states, contacts, dt):
    """Return source phase boundaries and weak grasp geometry, never reset states."""
    states = np.asarray(states, dtype=np.float64)
    contacts = np.asarray(contacts, dtype=np.float64)
    if states.ndim != 2 or len(states) < 3 or states.shape[1] < 44:
        raise ValueError("raw_states must have at least three aligned 44+ component frames")
    if contacts.shape != (len(states), 5):
        raise ValueError("contacts must be aligned five-finger source confidence")
    if not np.isfinite(states[:, :44]).all() or not np.isfinite(contacts).all():
        raise ValueError("nonfinite pose or contact confidence")
    for rotation in (states[:, 3:7], states[:, 40:44]):
        if not np.allclose(np.linalg.norm(rotation, axis=-1), 1, atol=1e-3, rtol=0):
            raise ValueError("expected unit wxyz quaternions")
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    steps = max(1, math.ceil(0.10 / dt - 1e-6))
    touch_mask = contacts.max(axis=-1) > 0.4
    lift_mask = (states[:, 39] - states[0, 39]) > 0.025
    touch = _first_sustained(touch_mask, steps)
    lift = None if touch is None else _first_sustained(lift_mask, steps, touch)
    # A weak end-of-grasp cue is available only while the source shows both
    # contact and lift. A released endpoint contributes no pose prior.
    post_lift = np.arange(len(states)) >= lift if lift is not None else np.zeros(len(states), bool)
    in_grasp = touch_mask & lift_mask & post_lift
    edges = np.flatnonzero(np.diff(np.r_[False, in_grasp, False]))
    windows = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= steps]
    direction = None
    if windows:
        _, end = windows[-1]
        mean = _object_relative_wrist(states[end - steps:end]).mean(axis=0)
        norm = np.linalg.norm(mean)
        if norm > 1e-8:
            direction = (mean / norm).tolist()
    return dict(
        touch_frame=touch,
        lift_frame=lift,
        source_last_frame_contact_prior=bool(windows and windows[-1][1] == len(states)),
        grasp_prior_frames=int(sum(end - start for start, end in windows)),
        object_relative_wrist_direction=direction,
    )


def audit(cache, manifest_path, object_id=1, dt=0.02):
    """Validate source identity, split isolation and time alignment before training."""
    manifest_bytes = Path(manifest_path).read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["object_id"] != object_id:
        raise ValueError("manifest object mismatch")
    seen = set()
    results = {}
    for split in ("train", "val", "test"):
        names = manifest["splits"][split]
        if len(set(names)) != len(names) or seen.intersection(names):
            raise ValueError(f"duplicate source within or across splits: {split}")
        if not names:
            raise ValueError(f"empty {split} split")
        seen.update(names)
        clips = []
        for name in names:
            path = Path(cache) / split / (name.replace("/", "__") + ".npz")
            with np.load(path, allow_pickle=False) as row:
                if int(row["object_id"]) != object_id or str(row["source"]) != name:
                    raise ValueError(f"source/object mismatch: {path}")
                if not math.isclose(float(row["dt"]), dt, abs_tol=1e-7, rel_tol=0):
                    raise ValueError(f"control rate mismatch: {path}")
                raw = row["raw_states"]
                clips.append(dict(
                    source=name, source_start=int(row["source_start"]), frames=len(raw),
                    **phase_priors(raw, row["contacts"], dt),
                ))
        results[split] = clips
    return dict(
        object_id=object_id, dt=dt,
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(), splits=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="artifacts/contact_intent_002_20261106")
    parser.add_argument("--manifest", default="artifacts/object_reference_002_v3/split_manifest.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = audit(args.cache, args.manifest)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
