"""Lightweight entry points; the launcher reuses DexEffect's existing Python."""

import argparse
from pathlib import Path
import json
import sys
import os
from .config import Config


def parser():
    p = argparse.ArgumentParser(description="HandMimic: DexYCB → Inspire → one joint WM → BPTT")
    sub = p.add_subparsers(dest="command", required=True)
    for command in (
        "doctor",
        "prepare",
        "prepare-affordance",
        "prepare-viz",
        "upgrade-cache",
        "train",
        "evaluate",
        "smoke",
        "diagnose",
        "visualize",
    ):
        q = sub.add_parser(command)
        q.add_argument("--config")
        q.add_argument("--device")
        q.add_argument("--backend", choices=["native", "warp"])
        q.add_argument("--object-id", type=int)
        q.add_argument("--num-envs", type=int)
        if command == "upgrade-cache":
            q.add_argument("--split", choices=["train", "val", "test"])
        if command in ("prepare", "prepare-viz", "prepare-affordance"):
            q.add_argument("--sequence", action="append", dest="names")
            q.add_argument("--limit", type=int, default=1)
            q.add_argument("--split", choices=["train", "val", "test", "all"], default="train")
        if command == "train":
            q.add_argument("--iterations", type=int)
            q.add_argument("--run-dir")
            q.add_argument("--resume")
        if command == "evaluate":
            q.add_argument("--checkpoint", required=True)
            q.add_argument("--split", choices=["train", "val", "test"], default="test")
            q.add_argument("--limit", type=int)
            q.add_argument("--output", default="artifacts/evaluation")
        if command in ("diagnose", "visualize"):
            q.add_argument("--checkpoint", required=True)
            q.add_argument("--output", required=True)
            if command == "diagnose":
                q.add_argument("--split", choices=["train", "val", "test"], default="test")
                q.add_argument("--initial-checkpoint")
            else:
                q.add_argument("--evaluation", required=True)
        if command == "smoke":
            q.add_argument("--steps", type=int, default=10)
    return p


def doctor(cfg):
    import importlib
    import torch

    report = dict(
        python=sys.executable,
        torch=torch.__version__,
        cuda=torch.cuda.is_available(),
        device=cfg.device,
        physical_gpu=os.getenv("HANDMIMIC_PHYSICAL_GPU", "not isolated"),
        paths={k: str(v) for k, v in vars(cfg.paths).items()},
    )
    for name in ("mujoco", "mujoco_warp", "warp", "mjlab", "dex_retargeting"):
        m = importlib.import_module(name)
        report[name] = dict(path=m.__file__, version=getattr(m, "__version__", "source checkout"))
    for name in ("dataset", "retarget", "object_assets"):
        if not Path(getattr(cfg.paths, name)).exists():
            raise FileNotFoundError(getattr(cfg.paths, name))
    print(json.dumps(report, indent=2))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "two-stage":
        from .two_stage.cli import main as two_stage_main

        return two_stage_main(sys.argv[2:])
    a = parser().parse_args()
    keys = ("device", "backend", "object_id", "num_envs", "iterations", "run_dir")
    cfg = Config.load(a.config, **{k: getattr(a, k, None) for k in keys})

    def isolate_device(config):
        if os.getenv("HANDMIMIC_PHYSICAL_GPU") is not None and config.device.startswith("cuda"):
            # Configuration uses physical ordinals; CUDA uses logical 0 after isolation.
            config.device = "cuda:0"

    isolate_device(cfg)
    # Retargeting stays an external local dependency, installed in the shared runtime.
    retarget_src = Path(cfg.paths.retarget) / "src"
    if retarget_src.exists():
        sys.path.insert(0, str(retarget_src))
    if a.command == "doctor":
        doctor(cfg)
    elif a.command == "prepare":
        if cfg.task in ("object_trajectory", "endpoint_trajectory"):
            from .data.object_reference import prepare_object_reference

            for split in ("train", "val", "test") if a.split == "all" else (a.split,):
                print(json.dumps(prepare_object_reference(cfg, split, a.limit, a.names), indent=2))
        else:
            from .data.prepare import prepare

            prepare(cfg, a.names, a.limit, cfg.object_id, a.split)
    elif a.command == "prepare-viz":
        from .data.object_viz import prepare_viz

        for split in ("train", "val", "test") if a.split == "all" else (a.split,):
            print(json.dumps(prepare_viz(cfg, split), indent=2))
    elif a.command == "prepare-affordance":
        from .data.contact_regions import prepare_affordance

        for split in ("train", "val", "test") if a.split == "all" else (a.split,):
            print(json.dumps(prepare_affordance(cfg, split, a.limit, a.names), indent=2))
    elif a.command == "upgrade-cache":
        from .data.derived import upgrade_cache

        print(json.dumps(upgrade_cache(cfg, a.split), indent=2))
    elif a.command == "train":
        if cfg.task in ("object_trajectory", "endpoint_trajectory"):
            from .object_trainer import ObjectTrajectoryTrainer as Trainer
        else:
            from .trainer import Trainer

        trainer = Trainer(cfg)
        if a.resume:
            trainer.resume(a.resume)
        trainer.train()
    elif a.command in ("evaluate", "diagnose", "visualize"):
        import torch
        from .config import Paths

        # Architecture and timing come from the checkpoint unless explicitly configured.
        if not a.config:
            d = torch.load(a.checkpoint, map_location="cpu", weights_only=False)["config"]
            paths = Paths(**d.pop("paths"))
            cfg = Config(paths=paths, **d)
            cfg.device = a.device or Config().device
            for k in ("device", "backend", "object_id"):
                if getattr(a, k, None) is not None:
                    setattr(cfg, k, getattr(a, k))
            isolate_device(cfg)
        if a.command == "evaluate":
            if cfg.task in ("object_trajectory", "endpoint_trajectory"):
                from .object_evaluate import evaluate
            else:
                from .evaluate import evaluate

            report = evaluate(
                cfg, checkpoint=a.checkpoint, split=a.split, limit=a.limit, output=a.output
            )
            out = Path(a.output)
            out.mkdir(parents=True, exist_ok=True)
            (out / "report.json").write_text(json.dumps(report, indent=2))
        elif a.command == "diagnose":
            if cfg.task in ("object_trajectory", "endpoint_trajectory"):
                from .object_evaluate import evaluate_dynamics
            else:
                from .diagnostics import evaluate_dynamics

            report = evaluate_dynamics(
                cfg, a.checkpoint, a.split, initial_checkpoint=a.initial_checkpoint
            )
            Path(a.output).parent.mkdir(parents=True, exist_ok=True)
            Path(a.output).write_text(json.dumps(report, indent=2))
        else:
            if cfg.task in ("object_trajectory", "endpoint_trajectory"):
                from .data.object_viz import render_triptych
            else:
                from .visualize import render_triptych

            report = render_triptych(cfg, a.evaluation, a.output)
        print(json.dumps(report, indent=2))
    elif a.command == "smoke":
        from .data.library import MotionLibrary
        from .trainer import Runner
        import torch

        lib = MotionLibrary(cfg.paths.cache, object_id=cfg.object_id, device=cfg.device)
        runner = Runner(cfg, lib, sorted(lib.object_ids)[0], cfg.num_envs)
        try:
            for t in range(a.steps):
                s = runner.env.state()
                a = torch.zeros_like(s[:, :12])
                a[:, 6:] = -1
                nxt, info = runner.env.step(a)
                if not info["valid"].all():
                    raise RuntimeError("nonfinite physics in smoke")
            print(
                json.dumps(
                    dict(
                        steps=a.steps,
                        worlds=cfg.num_envs,
                        state_shape=list(nxt.shape),
                        max_abs_state=float(nxt[:, :50].abs().max()),
                        backend=cfg.backend,
                    )
                )
            )
        finally:
            runner.env.close()


if __name__ == "__main__":
    main()
