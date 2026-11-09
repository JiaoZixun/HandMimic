"""Algorithm A.1 single-GPU loop, deliberately separate from legacy contact trainers."""

from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import random
import subprocess
import time
import numpy as np
import torch
from .core import WorldModel, Policy, Critic, STATE_DIM, ACTION_DIM, XI_DIM
from .data import Library, sha256
from .env import make_scene
from .learning import Learner
from .replay import ReplayBuffer
from .runner import Runner
from .schedule import cosine_lr


def provenance(cfg, libraries):
    root = Path(__file__).resolve().parents[3]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    files = [p for p in root.joinpath("src/handmimic").rglob("*.py")]
    files += list(root.joinpath("assets/robots/inspire_hand").rglob("*"))
    files += [root / "configs/origin_supermimic_can_500.yaml", root / "scripts/hm-supermimic"]
    checksums = {str(p.relative_to(root)): sha256(p) for p in files if p.is_file()}
    manifest_bytes = json.dumps(checksums, sort_keys=True).encode()
    return dict(
        git_revision=git("rev-parse", "HEAD"),
        git_branch=git("branch", "--show-current"),
        git_dirty=bool(git("status", "--porcelain")),
        source_checksums=checksums,
        source_tree_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        manifest_sha256=sha256(cfg.manifest),
        input_scene_sha256=sha256(cfg.scene),
        config=asdict(cfg),
        data={lib.split: lib.provenance for lib in libraries},
        paper="arXiv:2610.28480v1",
        public_reproduction_commit="f8f60d7bbdba68468c050ef100af02d752ca238e",
        torch_version=str(torch.__version__),
        simulator="MuJoCo " + mujoco_version(),
        physical_gpu=1,
    )


def mujoco_version():
    import mujoco

    return mujoco.__version__


def train(cfg):
    cfg.validate()
    out = Path(cfg.run_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"run directory is not empty: {out}; choose a fresh run_dir")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # Prevent expensive CPU oversubscription in GPU tensor orchestration.
    torch.set_num_threads(4)
    libs = [Library(cfg, split) for split in ("train", "val", "test")]
    lib = libs[0]  # val/test are audited and recorded, never sampled for learning
    prov = provenance(cfg, libs)
    if prov["git_dirty"]:
        raise RuntimeError("formal training requires a committed clean working tree")
    out.mkdir(parents=True)
    cfg.save(out / "config.yaml")
    scene = make_scene(cfg.scene, out / "tracking_scene.xml")
    prov["tracking_scene_sha256"] = sha256(scene)
    (out / "provenance.json").write_text(json.dumps(prov, indent=2))
    actor = Policy(cfg.history, cfg.future_frames).to(cfg.device)
    wm = WorldModel().to(cfg.device)
    critic = Critic(cfg.future_frames).to(cfg.device)
    learner = Learner(cfg, wm, actor, critic, lib)
    replay = ReplayBuffer(cfg.num_envs, cfg.replay_steps, STATE_DIM, ACTION_DIM, XI_DIM, cfg.device)
    runner = Runner(cfg, lib, scene, replay)
    updates, utd_acc = 0, 0.0
    start_time = time.monotonic()

    def save(step, name):
        data = dict(
            format="origin-supermimic-v1",
            config=asdict(cfg),
            iteration=step,
            num_updates=updates,
            actor=actor.state_dict(),
            wm=wm.state_dict(),
            critic=critic.state_dict(),
            sampler=runner.sampler.state_dict(),
            optimizers={
                k: getattr(learner, k).state_dict() for k in ("wm_opt", "actor_opt", "critic_opt")
            },
            provenance=prov,
            elapsed_seconds=time.monotonic() - start_time,
        )
        tmp = out / (name + ".tmp")
        torch.save(data, tmp)
        tmp.replace(out / name)

    try:
        save(0, "initial.pt")
        with (out / "metrics.jsonl").open("x") as log:
            for iteration in range(1, cfg.iterations + 1):
                metrics = runner.collect(actor)
                # Public schedule: warmup is INCLUDED in total_iterations.
                if iteration >= cfg.replay_fill:
                    utd_acc += cfg.utd
                    while utd_acc >= 1.0:
                        utd_acc -= 1.0
                        lr = cosine_lr(iteration, cfg.iterations, cfg.lr)
                        learner.set_lr(lr)
                        metrics.update(learner.fit_wm(replay))
                        metrics.update(learner.improve_policy(replay))
                        updates += 1
                        metrics["lr"] = lr
                metrics.update(
                    iteration=iteration,
                    updates=updates,
                    elapsed_seconds=time.monotonic() - start_time,
                )
                log.write(json.dumps(metrics, allow_nan=False) + "\n")
                log.flush()
                if iteration % 10 == 0 or iteration == cfg.iterations:
                    print(json.dumps(metrics), flush=True)
                if iteration % cfg.checkpoint_every == 0:
                    save(iteration, f"iter_{iteration:06d}.pt")
        save(cfg.iterations, "final.pt")
        result = dict(
            status="completed",
            iterations=cfg.iterations,
            updates=updates,
            checkpoint=str(out / "final.pt"),
            evaluation_status="not_run",
            vector_steps=cfg.iterations,
            environment_transitions=cfg.iterations * cfg.num_envs,
            elapsed_seconds=time.monotonic() - start_time,
        )
        (out / "training_result.json").write_text(json.dumps(result, indent=2))
        return result
    except BaseException as e:
        (out / "training_failure.json").write_text(
            json.dumps(
                dict(
                    status="failed",
                    error=repr(e),
                    last_completed_iteration=locals().get("iteration", 0) - 1,
                    elapsed_seconds=time.monotonic() - start_time,
                ),
                indent=2,
            )
        )
        raise
    finally:
        runner.env.close()
