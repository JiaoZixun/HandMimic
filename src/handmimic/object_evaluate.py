"""Object-effect evaluation on fixed DexYCB source clips and physical starts."""

from pathlib import Path
import json
import numpy as np
import torch

from .data.object_reference import ObjectReferenceLibrary
from .models import state as st
from .models.object_policy import ObjectActor
from .object_runner import ObjectRunner
from .object_task import BearingEstimator, ELAPSED
from .rewards import failure
from .rotations import conj, log, mul
from .schema import check_object_checkpoint
from .starts import bearing_certificate


@torch.no_grad()
def evaluate(cfg, actor=None, checkpoint=None, split="test", limit=None, output=None):
    if actor is None:
        saved = torch.load(checkpoint, map_location=cfg.device, weights_only=False)
        check_object_checkpoint(saved)
        actor = ObjectActor(cfg.hidden, cfg.history, 4).to(cfg.device)
        actor.load_state_dict(saved["actor"])
        estimator = BearingEstimator().to(cfg.device)
        estimator.load_state_dict(saved["estimator"])
    else:
        estimator = BearingEstimator().to(cfg.device)
        estimator.eval()

    library = ObjectReferenceLibrary(
        cfg.paths.cache,
        split,
        cfg.device,
        cfg.dt,
        cfg.grasp_buffer_seconds,
    )
    actor.eval()
    runner = ObjectRunner(cfg, library, 1)
    clips = min(len(library.clips), limit) if limit is not None else len(library.clips)
    reports = []
    try:
        for clip_id in range(clips):
            ids = torch.zeros(1, dtype=torch.long, device=cfg.device)
            clip = torch.tensor([clip_id], dtype=torch.long, device=cfg.device)
            runner.reset(ids, clip_ids=clip, home_only=True)
            initial = runner.env.state()[0].cpu().numpy().copy()
            trace, memories, positions, angles = [], [], [], []
            events = {}
            consecutive = longest = 0
            failed = False
            steps = int(cfg.episode_seconds / cfg.dt)

            for index in range(steps):
                state = runner.env.state()
                goals = library.goals(state, runner.ids, runner.task)
                action = actor(runner.history, goals, runner.geometry)
                nxt, info = runner.env.step(action)
                info["dt"] = cfg.dt
                runner.advance(state, nxt, info, estimator)
                physical = bearing_certificate(info, cfg.lift_clearance, cfg.max_slip)
                consecutive = consecutive + 1 if bool(physical[0]) else 0
                longest = max(longest, consecutive)
                measured = runner.monitor.update(nxt, info, runner.task[:, ELAPSED])
                ref = library.reference(runner.ids, runner.monitor.task)
                pos_error = float((nxt[:, st.OP] - ref["position"]).norm(dim=-1)[0])
                rot_error = float(
                    log(mul(conj(ref["quaternion"]), nxt[:, st.OQ])).norm(dim=-1)[0]
                )
                positions.append(pos_error)
                angles.append(rot_error)
                trace.append(nxt[0].cpu().numpy())
                memories.append(runner.task[0].cpu().numpy())
                for name, hit in (
                    ("contact", bool((info["contacts"][0, :6] > 0).any())),
                    ("opposed", float(info["opposed"][0]) > 0.5),
                    ("bearing", bool(physical[0])),
                    ("transport", float(runner.monitor.clock[0]) > 0),
                ):
                    if hit:
                        events.setdefault(name, (index + 1) * cfg.dt)
                failed = bool(failure(nxt, clearance=info["clearance"])[0] | ~info["valid"][0])
                if failed or bool(measured["success"][0]) or bool(runner.timeout()[0]):
                    break

            success = bool(runner.monitor.success[0])
            reports.append(
                dict(
                    source_id=library.clips[clip_id]["source_id"],
                    clip=library.paths[clip_id],
                    object_id=1,
                    start_source="static_tabletop_open_hand",
                    failed=failed,
                    success=success,
                    grasp_2s_success=longest * cfg.dt >= cfg.hold_seconds,
                    transport_success=success,
                    longest_bearing_seconds=longest * cfg.dt,
                    executed_steps=len(trace),
                    executed_seconds=len(trace) * cfg.dt,
                    object_position_rmse_m=float(np.sqrt(np.mean(np.square(positions)))),
                    object_rotation_rmse_rad=float(np.sqrt(np.mean(np.square(angles)))),
                    events=events,
                    failure_reason="invalid_physics" if failed else ("success" if success else "timeout"),
                )
            )
            if output:
                out = Path(output)
                out.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    out / f"rollout_{clip_id:04d}.npz",
                    states=np.asarray(trace),
                    initial_state=initial,
                    tasks=np.asarray(memories),
                    source_id=np.asarray(library.clips[clip_id]["source_id"]),
                )
    finally:
        runner.env.close()

    success_rate = float(np.mean([item["success"] for item in reports])) if reports else 0.0
    return dict(
        split=split,
        object_id=1,
        requested_limit=limit,
        evaluated_clips=len(reports),
        available_clips=len(library.clips),
        success_rate=success_rate,
        grasp_2s_success_rate=(
            float(np.mean([item["grasp_2s_success"] for item in reports])) if reports else 0.0
        ),
        transport_success_rate=success_rate,
        failure_rate=float(np.mean([item["failed"] for item in reports])) if reports else 0.0,
        clips=reports,
    )


def evaluate_dynamics(cfg, checkpoint, split="test", initial_checkpoint=None):
    """Return the held-out causal-response audit saved by the trainer."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    check_object_checkpoint(saved)
    report_path = Path(checkpoint).parent / "wm_validation.json"
    if not report_path.exists():
        return dict(
            split=split,
            available=False,
            reason="checkpoint has no held-out world-model response report",
        )
    report = json.loads(report_path.read_text())
    report.update(split=split, available=True, source=str(report_path))
    if initial_checkpoint:
        initial = torch.load(initial_checkpoint, map_location="cpu", weights_only=False)
        check_object_checkpoint(initial)
        report["initial_iteration"] = initial["iteration"]
    return report
