"""Separate, auditable CLI: no dispatch through legacy contact/object objectives."""

import argparse
from dataclasses import replace
from pathlib import Path
import json
import os
from .config import Config


def main():
    parser = argparse.ArgumentParser(description="Original SuperMimic Inspire tracking")
    parser.add_argument("command", choices=("audit", "train", "evaluate", "visualize"))
    parser.add_argument("--config", default="configs/origin_supermimic_can_500.yaml")
    parser.add_argument("--checkpoint")
    parser.add_argument("--evaluation")
    parser.add_argument("--output", default="artifacts/origin_supermimic_audit.json")
    parser.add_argument("--split", choices=("all", "train", "val", "test"), default="all")
    args = parser.parse_args()
    cfg = Config.load(args.config)
    if cfg.device.startswith("cuda"):
        if os.getenv("CUDA_VISIBLE_DEVICES") != "1":
            raise RuntimeError(
                "use scripts/hm-supermimic: physical GPU 1 must be isolated before Torch import"
            )
        cfg.device = "cuda:0"
    if args.command == "audit":
        from .data import Library
        from .train import provenance

        libraries = [Library(cfg, split, device="cpu") for split in ("train", "val", "test")]
        report = dict(
            status="data_and_config_audit_passed",
            training_started=False,
            splits={
                lib.split: dict(
                    clips=len(lib.sources),
                    frames=len(lib.states),
                    bins=lib.num_bins,
                    min_frames=int(lib.lengths.min()),
                    max_frames=int(lib.lengths.max()),
                )
                for lib in libraries
            },
            provenance=provenance(cfg, libraries),
        )
        dest = Path(args.output)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, indent=2))
        print(json.dumps({k: v for k, v in report.items() if k != "provenance"}, indent=2))
    elif args.command == "train":
        from .train import train

        print(json.dumps(train(cfg), indent=2))
    elif args.command == "visualize":
        if not args.evaluation:
            parser.error("visualize requires --evaluation")
        from .visualize import visualize

        print(json.dumps(visualize(cfg, args.evaluation, args.output), indent=2))
    else:
        if not args.checkpoint:
            parser.error("evaluate requires --checkpoint")
        # Checkpoint defines morphology, timing and architecture. Do not silently
        # evaluate a different configuration passed on the command line.
        import torch

        pack = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg = Config(**pack["config"])
        cfg.validate()
        if cfg.device.startswith("cuda"):
            if os.getenv("CUDA_VISIBLE_DEVICES") != "1":
                raise RuntimeError("evaluation must use physical GPU 1")
            cfg = replace(cfg, device="cuda:0")
        from .evaluate import evaluate

        splits = ("train", "val", "test") if args.split == "all" else (args.split,)
        print(json.dumps(evaluate(cfg, args.checkpoint, args.output, splits), indent=2))


if __name__ == "__main__":
    main()
