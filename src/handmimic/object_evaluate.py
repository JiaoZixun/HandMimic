"""Object-effect evaluation on fixed DexYCB source clips and physical starts."""

from pathlib import Path
import json
import hashlib
import os
import subprocess
import numpy as np
import torch

from .data.object_reference import ObjectReferenceLibrary
from .models import state as st
from .models.object_policy import ObjectActor
from .models.endpoint_policy import EndpointPolicy
from .object_runner import ObjectRunner
from .object_task import BearingEstimator, ELAPSED, LATCH, LOSS_TIME
from .rewards import failure
from .rotations import conj, log, mul
from .schema import check_object_checkpoint, check_endpoint_checkpoint
from .models.endpoint_policy import endpoint_observation


@torch.no_grad()
def evaluate(cfg, actor=None, checkpoint=None, split="test", limit=None, output=None, estimator=None):
    if actor is None:
        saved = torch.load(checkpoint, map_location=cfg.device, weights_only=False)
        endpoint_mode = cfg.task == "endpoint_trajectory"
        (check_endpoint_checkpoint if endpoint_mode else check_object_checkpoint)(saved)
        actor = (EndpointPolicy(cfg.hidden, cfg.history, 4).to(cfg.device) if endpoint_mode
                 else ObjectActor(cfg.hidden, cfg.history, 4).to(cfg.device))
        actor.load_state_dict(saved["actor"])
        estimator = BearingEstimator().to(cfg.device)
        estimator.load_state_dict(saved["estimator"])
    elif estimator is None:
        raise ValueError("evaluating an in-memory actor also requires its trained bearing estimator")
    estimator.eval()

    library = ObjectReferenceLibrary(
        cfg.paths.cache,
        split,
        cfg.device,
        cfg.dt,
        cfg.grasp_buffer_seconds,
        cfg.object_id,
        use_affordance=cfg.use_affordance,
        require_fixed_intent=cfg.task == "endpoint_trajectory",
    )
    was_training = actor.training
    actor.eval()
    runner = ObjectRunner(cfg, library, 1)
    clips = min(len(library.clips), limit) if limit is not None else len(library.clips)
    reports = []
    try:
        for trial_index in range(clips * cfg.eval_trials):
            clip_id, trial = divmod(trial_index, cfg.eval_trials)
            seed = cfg.eval_seed + trial_index
            ids = torch.zeros(1, dtype=torch.long, device=cfg.device)
            clip = torch.tensor([clip_id], dtype=torch.long, device=cfg.device)
            runner.reset(ids, clip_ids=clip, home_only=True, seed=seed)
            initial = runner.env.state()[0].cpu().numpy().copy()
            trace, memories, positions, angles, endpoint_errors = [], [], [], [], []
            events = {}
            physical_trace, saturation = [], []
            consecutive = longest = 0
            failed = False
            steps = int(cfg.episode_seconds / cfg.dt)

            for index in range(steps):
                state = runner.env.state()
                goals = (
                    library.endpoint_goals(state, runner.ids, runner.task)
                    if runner.endpoint_mode
                    else library.goals(state, runner.ids, runner.task)
                )
                if runner.endpoint_mode:
                    reference = library.hand_reference_at(runner.ids, runner.history[:, -1, :24])
                    action, targets, endpoints = actor.act(
                        runner.history, goals, runner.geometry, state, reference
                    )
                    confidence = library.fixed_intent_confidence[clip_id]
                else:
                    action = actor(runner.history, goals, runner.geometry)
                    targets = None
                saturation.append((action[0, 6:].abs() > 0.95).float().cpu().numpy())
                nxt, info = (
                    runner.env.step_targets(targets, action)
                    if runner.endpoint_mode
                    else runner.env.step(action)
                )
                info["dt"] = cfg.dt
                if runner.endpoint_mode:
                    actual_tips = endpoint_observation(nxt)[0, :15].reshape(5, 3)
                    distances = (actual_tips - library.fixed_intent_anchor[clip_id]).norm(dim=-1)
                    endpoint_errors.append(float((distances * confidence).sum() / confidence.sum().clamp_min(1e-6)))
                    if bool(((distances <= library.fixed_intent_radius[clip_id] + 0.01)
                             & (confidence > 0.05)).any()):
                        events.setdefault("intent_region_reached", (index + 1) * cfg.dt)
                runner.advance(state, nxt, info, estimator)
                physical = runner.bearing(info)
                consecutive = consecutive + 1 if bool(physical[0]) else 0
                longest = max(longest, consecutive)
                measured = runner.monitor.update(nxt, info, runner.task[:, ELAPSED], task=runner.task)
                ref = library.reference(runner.ids, runner.monitor.task)
                pos_error = float((nxt[:, st.OP] - ref["position"]).norm(dim=-1)[0])
                rot_error = float(
                    log(mul(conj(ref["quaternion"]), nxt[:, st.OQ])).norm(dim=-1)[0]
                )
                positions.append(pos_error)
                angles.append(rot_error)
                trace.append(nxt[0].cpu().numpy())
                memories.append(runner.task[0].cpu().numpy())
                physical_trace.append({
                    name: info[name][0].cpu().numpy()
                    for name in ("normal_load", "impulse", "angular_impulse", "slip", "clearance", "opposed", "contacts", "valid")
                })
                simultaneous = float(info["opposed"][0]) > 0.5
                weight = float(info["weight"][0])
                unloaded = (
                    (simultaneous or runner.endpoint_mode)
                    and float(info["impulse"][0, 6, 2]) < 0.15 * weight * cfg.dt
                    and float(info["impulse"][0, :6, 2].sum()) > 0.45 * weight * cfg.dt
                )
                moved = float((nxt[0, st.OP] - runner.monitor.task[0, :3]).norm()) > 0.01
                for name, hit in (
                    ("contact", bool((info["contacts"][0, :6] > 0).any())),
                    ("opposed_clamp", simultaneous),
                    ("table_unloaded", unloaded),
                    ("bearing", bool(physical[0])),
                    ("certified_012s", consecutive >= cfg.certify_steps),
                    ("reference_motion_start", float(runner.monitor.clock[0]) > 0),
                    ("transport", bool(physical[0]) and moved and pos_error < 0.03),
                ):
                    if hit:
                        events.setdefault(name, (index + 1) * cfg.dt)
                physical_failure = bool(failure(nxt, clearance=info["clearance"])[0] | ~info["valid"][0])
                failed = physical_failure or bool(runner.timeout()[0])
                if failed or bool(measured["success"][0]) or bool(runner.timeout()[0]):
                    break

            success = bool(runner.monitor.success[0])
            trajectory_seconds = float((library.lengths[clip_id] - 1) * cfg.dt)
            unexecuted = max(0.0, trajectory_seconds - float(runner.monitor.clock[0]))
            reason = (
                "invalid_physics_or_bounds" if physical_failure else
                "success" if success else
                "bearing_lost" if float(runner.task[0, LOSS_TIME]) >= cfg.bearing_loss_timeout else
                "grasp_window_timeout" if float(runner.task[0, LATCH]) < 0.5 else
                "timeout_without_contact" if "contact" not in events else
                "timeout_without_opposition" if not runner.endpoint_mode and "opposed_clamp" not in events else
                "timeout_without_unloading" if "table_unloaded" not in events else
                "timeout_without_012s_bearing" if "certified_012s" not in events else
                "lost_bearing_or_transport"
            )
            reports.append(
                dict(
                    source_id=library.clips[clip_id]["source_id"],
                    clip=library.paths[clip_id],
                    object_id=library.object_id,
                    trial=trial,
                    seed=seed,
                    rollout_file=f"rollout_{trial_index:04d}.npz",
                    start_source="static_tabletop_open_hand",
                    failed=failed,
                    success=success,
                    grasp_2s_success=longest * cfg.dt >= cfg.hold_seconds,
                    transport_success=success,
                    longest_bearing_seconds=longest * cfg.dt,
                    terminal_goal_hold_seconds=float(runner.monitor.hold[0]) * cfg.dt,
                    executed_steps=len(trace),
                    executed_seconds=len(trace) * cfg.dt,
                    reference_duration_seconds=trajectory_seconds,
                    unexecuted_reference_seconds=unexecuted,
                    path_inlier_fraction=float(measured["path_inlier_fraction"][0]),
                    path_landmark_coverage=float(measured["path_coverage"][0]),
                    object_position_rmse_m=float(np.sqrt(np.mean(np.square(positions)))),
                    object_rotation_rmse_rad=float(np.sqrt(np.mean(np.square(angles)))),
                    intent_mode="contact_to_carry_intersection" if runner.endpoint_mode else None,
                    fixed_intent_source_frames=(library.fixed_intent_source_frames[clip_id].tolist() if runner.endpoint_mode else None),
                    endpoint_intent_error_m=(float(np.mean(endpoint_errors)) if endpoint_errors else None),
                    events=events,
                    finger_action_saturation=np.mean(saturation, axis=0).tolist(),
                    opposed_contact_fraction=float(np.mean([item["opposed"] > 0.5 for item in physical_trace])),
                    failure_reason=reason,
                )
            )
            if output:
                out = Path(output)
                out.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    out / f"rollout_{trial_index:04d}.npz",
                    states=np.asarray(trace),
                    initial_state=initial,
                    tasks=np.asarray(memories),
                    source_id=np.asarray(library.clips[clip_id]["source_id"]),
                    trial=np.asarray(trial),
                    seed=np.asarray(seed),
                    **{name: np.stack([item[name] for item in physical_trace]) for name in physical_trace[0]},
                )
    finally:
        runner.env.close()
        actor.train(was_training)

    success_rate = float(np.mean([item["success"] for item in reports])) if reports else 0.0
    return dict(
        split=split,
        object_id=library.object_id,
        eval_trials=cfg.eval_trials,
        eval_seed=cfg.eval_seed,
        requested_limit=limit,
        evaluated_clips=clips,
        evaluated_episodes=len(reports),
        available_clips=len(library.clips),
        success_rate=success_rate,
        grasp_2s_success_rate=(
            float(np.mean([item["grasp_2s_success"] for item in reports])) if reports else 0.0
        ),
        transport_success_rate=success_rate,
        failure_rate=float(np.mean([item["failed"] for item in reports])) if reports else 0.0,
        first_contact_rate=float(np.mean(["contact" in item["events"] for item in reports])) if reports else 0.0,
        opposed_load_rate=float(np.mean(["opposed_clamp" in item["events"] for item in reports])) if reports else 0.0,
        table_unload_rate=float(np.mean(["table_unloaded" in item["events"] for item in reports])) if reports else 0.0,
        bearing_012s_rate=float(np.mean(["certified_012s" in item["events"] for item in reports])) if reports else 0.0,
        intent_region_reached_rate=float(np.mean(["intent_region_reached" in item["events"] for item in reports])) if reports else 0.0,
        endpoint_intent_error_m=(
            float(np.mean([item["endpoint_intent_error_m"] for item in reports if item["endpoint_intent_error_m"] is not None]))
            if any(item["endpoint_intent_error_m"] is not None for item in reports) else None
        ),
        provenance=dict(
            checkpoint=str(checkpoint) if checkpoint else None,
            checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() if checkpoint else None,
            git_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            physical_gpu=os.getenv("HANDMIMIC_PHYSICAL_GPU"),
            evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        ),
        clips=reports,
    )


def evaluate_dynamics(cfg, checkpoint, split="test", initial_checkpoint=None):
    """Return the held-out causal-response audit saved by the trainer."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    (check_endpoint_checkpoint if cfg.task == "endpoint_trajectory" else check_object_checkpoint)(saved)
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
        (check_endpoint_checkpoint if cfg.task == "endpoint_trajectory" else check_object_checkpoint)(initial)
        report["initial_iteration"] = initial["iteration"]
    return report
