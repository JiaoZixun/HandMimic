"""Explicit prepare/check/train/evaluate/audit entry points; nothing trains implicitly."""

import argparse
import json
from pathlib import Path
import sys

from .config import TwoStageConfig


def parser():
    p = argparse.ArgumentParser(description="DexEffect two-stage contact experiments")
    commands = p.add_subparsers(dest="command", required=True)
    for name in ("prepare", "check", "train", "evaluate", "audit-release", "validate-wm"):
        q = commands.add_parser(name)
        q.add_argument("--config", required=True)
        q.add_argument("--device")
        q.add_argument("--backend", choices=("native", "warp"))
        if name in ("evaluate", "validate-wm"):
            q.add_argument("--checkpoint", required=True)
            q.add_argument("--output", required=True)
        if name == "evaluate":
            q.add_argument("--split", choices=("train", "val", "test"), default="test")
        if name == "audit-release":
            q.add_argument("--output", required=True)
    return p


def check(cfg):
    """Read-only cache/config verification, without constructing physics or optimizers."""
    import numpy as np
    from . import SCHEMA

    root = Path(cfg.cache)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["schema_version"] != SCHEMA:
        raise ValueError("incompatible prepared data")
    if manifest["candidate_mode"] != cfg.candidate_mode:
        raise ValueError("candidate representation differs from prepared cache")
    seen = set()
    counts = {}
    for split, names in manifest["source_splits"].items():
        if seen.intersection(names):
            raise ValueError("source leakage across splits")
        seen.update(names)
        counts[split] = len(names)
        for name in names:
            directory = root / split / name.replace("/", "__")
            with (
                np.load(directory / "reference.npz") as r,
                np.load(directory / f"{cfg.hand}.npz") as h,
            ):
                if str(h["source_id"]) != name or str(r["source_id"]) != name:
                    raise ValueError("source mismatch")
                assert h["supported_mask"].shape == (54,)
                assert h["patches"].shape == (18, cfg.patch_samples, 7)
                assert np.isfinite(h["patches"]).all()
                assert (np.diff(r["control_source_time"]) > 0).all()
                assert np.allclose(np.diff(r["control_source_time"]), cfg.dt)
                assert (np.diff(r["control_source_frame"]) > 0).all()
    return dict(
        source_counts=counts,
        total_sources=len(seen),
        stage=cfg.stage,
        hand=cfg.hand,
        training_started=False,
        physics_executed=False,
        coverage=manifest["hands"],
    )


def main(argv=None):
    import os

    # Isolate before imports of Torch/Warp, including direct module invocation.
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ["HANDMIMIC_PHYSICAL_GPU"] = "1"
    a = parser().parse_args(argv)
    cfg = TwoStageConfig.load(a.config, device=a.device, backend=a.backend)
    if cfg.device.startswith("cuda"):
        cfg.device = "cuda:0"
    if a.command == "prepare":
        from .data import prepare

        result = prepare(cfg)
    elif a.command == "check":
        result = check(cfg)
    elif a.command == "train":
        from .train import Trainer

        Trainer(cfg).train()
        return
    elif a.command == "evaluate":
        from .evaluate import evaluate

        result = evaluate(cfg, a.checkpoint, a.split, a.output)
    elif a.command == "audit-release":
        from .audit import release_audit

        result = release_audit(cfg, a.output)
    else:
        from .train import load_policy
        from .world import ContactWorld
        from .surface import FunctionalSurface
        from .validation import validate

        policy, saved = load_policy(a.checkpoint, cfg)
        surface = FunctionalSurface(cfg.cache).to(cfg.device)
        world = ContactWorld(cfg, surface).to(cfg.device)
        world.load_state_dict(saved["world"])
        stage_a = None
        if cfg.stage == "B":
            stage_a, _ = load_policy(cfg.stage_a_checkpoint, cfg)
        result = validate(cfg, policy, world, surface, stage_a)
        Path(a.output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
