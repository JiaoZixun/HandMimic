#!/usr/bin/env python
"""Single-GPU training and evaluation using the current Git working tree."""

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/formal.yaml")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--minutes", type=float, default=180)
    parser.add_argument("--physical-gpu", type=int, default=int(os.getenv("HANDMIMIC_PHYSICAL_GPU", "1")))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    run = Path(args.run_dir).resolve()
    run.mkdir(parents=True, exist_ok=True)
    status = run / "pipeline_status.json"
    if status.exists() or (run / "latest.pt").exists():
        raise RuntimeError("Choose a fresh run directory")
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    manifest = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in sorted(filter(None, tracked))
        if (root / name).is_file()
    }
    (run / "source_manifest.json").write_text(json.dumps(manifest, indent=2))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)
    (run / "git_revision.json").write_text(
        json.dumps(
            dict(
                commit=revision,
                dirty=bool(dirty),
                source_root=str(root),
                execution="current working tree; no source copies under runs",
            ),
            indent=2,
        )
    )
    sys.path.insert(0, str(root / "src"))
    from handmimic.config import Config

    cfg = Config.load(args.config, run_dir=str(run), max_minutes=args.minutes)
    cfg.paths.cache = str((root / cfg.paths.cache).resolve())
    cfg.save(run / "requested_config.yaml")
    refs = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(cfg.paths.cache).rglob("*"))
        if p.is_file()
    }
    (run / "data_manifest.json").write_text(json.dumps(refs, indent=2))
    state = dict(
        phase="initializing",
        created_at_utc=now(),
        pipeline_pid=os.getpid(),
        gpu=args.physical_gpu,
        minutes=args.minutes,
        num_envs=cfg.num_envs,
        source_root=str(root),
        git_commit=revision,
        train_eval_limit=100,
        stages=[],
    )

    def update(**values):
        state.update(values, updated_at_utc=now())
        temporary = status.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2))
        temporary.replace(status)

    env = dict(
        os.environ,
        PYTHONPATH=str(root / "src"),
        CUDA_VISIBLE_DEVICES=str(args.physical_gpu),
        HANDMIMIC_PHYSICAL_GPU=str(args.physical_gpu),
        MUJOCO_GL="egl",
        MUJOCO_EGL_DEVICE_ID=str(args.physical_gpu),
        PYOPENGL_PLATFORM="egl",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="4",
        __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json",
    )
    python = os.getenv("HANDMIMIC_PYTHON", "/data1/jiaozx/DexEffect/.venv/bin/python")

    def stage(name, cli_args, optional=False):
        command = [python, "-u", "-m", "handmimic.cli", *cli_args]
        update(phase=name, current_command=command, stage_started_at_utc=now())
        print(f"[{now()}] {name}", flush=True)
        with (run / f"{name}.log").open("w") as stream:
            child = subprocess.Popen(
                command, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT
            )
            update(child_pid=child.pid)
            exitcode = child.wait()
        state["stages"].append(dict(stage=name, returncode=exitcode, finished_at_utc=now()))
        update(child_pid=None)
        if exitcode:
            if optional:
                state.setdefault("warnings", []).append(f"{name} failed; see {name}.log")
                update()
                return False
            raise RuntimeError(f"{name} failed ({exitcode}); see {name}.log")
        return True

    update()
    try:
        stage("training", ["train", "--config", str(run / "requested_config.yaml")])
        checkpoint = run / "final.pt"
        if not checkpoint.exists():
            raise RuntimeError("Training did not produce final.pt")
        training_result = json.loads((run / "training_result.json").read_text())
        if not args.minutes and not training_result.get("completed"):
            raise RuntimeError("Iteration budget incomplete; final checkpoint is not the requested result")
        for split in ("train", "val", "test"):
            dest = run / f"eval_{split}"
            limit = ["--limit", "100"] if split == "train" else []
            stage(
                f"evaluate_{split}",
                [
                    "evaluate",
                    "--checkpoint",
                    str(checkpoint),
                    "--split",
                    split,
                    "--output",
                    str(dest),
                    *limit,
                ],
            )
            stage(
                f"physics_{split}",
                [
                    "diagnose",
                    "--checkpoint",
                    str(checkpoint),
                    "--initial-checkpoint",
                    str(run / "initial.pt"),
                    "--split",
                    split,
                    "--output",
                    str(run / f"physics_{split}.json"),
                ],
            )
            stage(
                f"visualize_{split}",
                [
                    "visualize",
                    "--checkpoint",
                    str(checkpoint),
                    "--evaluation",
                    str(dest),
                    "--output",
                    str(run / f"{split}_triptych.mp4"),
                ],
                optional=True,
            )
        lines = [
            "# Formal training evaluation",
            "",
            f"Training: {training_result['completed_iterations']} / {cfg.iterations} iterations. Wall limit: {args.minutes:g} minutes (0 means no limit). GPU {args.physical_gpu}. Environments: {cfg.num_envs}.",
            "",
            "| Split | Evaluated / available | Intent region | First contact | Opposed load | Table unload | Bearing 0.12 s | Grasp 2 s | Full transport |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for split in ("train", "val", "test"):
            result = json.loads((run / f"eval_{split}" / "report.json").read_text())
            lines.append(
                f"| {split} | {result['evaluated_clips']} / {result['available_clips']} | {result.get('intent_region_reached_rate', 0):.2%} | {result['first_contact_rate']:.2%} | {result['opposed_load_rate']:.2%} | {result['table_unload_rate']:.2%} | {result['bearing_012s_rate']:.2%} | {result['grasp_2s_success_rate']:.2%} | {result['transport_success_rate']:.2%} |"
            )
        lines += [
            "",
            "Train evaluation limit is 100 unique clips; all available clips are used when fewer exist.",
            "Videos, when available: train_triptych.mp4 and test_triptych.mp4. Fixed first clips, no selection by outcome.",
            ("Endpoint task success requires actual hand support, table unloading, clearance, low slip, ordered object motion and continuous hold time; opposition is diagnostic only."
             if cfg.task == "endpoint_trajectory" else
             "Success requires simultaneous loaded opposition, hand support, table unloading, clearance, low slip and actual continuous hold time.")
            + " Carry-snapshot diagnostics do not count toward tabletop task success.",
            ("Physics reports expose the trainer's last replay validation and held-out source-clip intervention groups; they are not new dynamics rollouts on each named evaluation split."
             if cfg.task in ("object_trajectory", "endpoint_trajectory") else
             "Physics reports compare contact-conditioned model errors against frozen-object, constant-velocity and initial-WM baselines on fresh simulator transitions."),
        ]
        (run / "EVALUATION.md").write_text("\n".join(lines) + "\n")
        update(phase="complete", completed_at_utc=now())
    except BaseException as error:
        update(phase="failed", error=str(error))
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
