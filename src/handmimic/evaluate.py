"""Full tabletop task evaluation. Only actual physics time can certify a 2 s grasp."""

from pathlib import Path
import numpy as np
import torch
from .data.library import MotionLibrary, future_goals
from .models import Actor, state as st
from .rewards import Rewards, failure
from .trainer import Runner, policy_action
from .starts import bearing_certificate
from .interaction import TAU, stage_weights
from .schema import check_checkpoint
from .rotations import log, mul, conj


def legacy_pose_threshold_success(failed, raw_pos, raw_angle):
    # NumPy comparisons return np.bool_, which json.dumps cannot serialize.
    return bool(not failed and np.mean(raw_pos) < 0.04 and np.mean(raw_angle) < 0.4)


@torch.no_grad()
def carry_diagnostic(cfg, runner, actor, snapshot):
    """Only a real continuously certified carry state; never a reference lift pose."""
    if snapshot is None:
        return dict(available=False, source="no real certified lift in this rollout")
    runner.env.restore(snapshot)
    runner.task = snapshot["task"].clone()
    runner.history = snapshot["history"].clone()
    ids = snapshot["clip"]
    pos = []
    rot = []
    held = 0
    best = 0
    for _ in range(int(cfg.hold_seconds / cfg.dt) + (int(runner.lib.lengths[ids][0])) + 100):
        s = runner.env.state()
        m = runner.task
        ref = runner.lib.reference(ids, m, 1)
        goals = future_goals(runner.lib, s, ids, m, cfg.future_frames)
        a = policy_action(actor, s, runner.history, goals, runner.geometry, ref, task=m)
        nxt, info = runner.env.step(a)
        info["dt"] = cfg.dt
        runner.advance(nxt, info)
        bearing = bool(bearing_certificate(info, cfg.lift_clearance, cfg.max_slip)[0])
        held = held + 1 if bearing else 0
        best = max(best, held)
        pos.append(float((nxt[:, st.OP] - ref["states"][:, st.OP]).norm()))
        rot.append(float(log(mul(conj(ref["states"][:, st.OQ]), nxt[:, st.OQ])).norm()))
        if bool(failure(nxt, clearance=info["clearance"])[0] | ~info["valid"][0]):
            break
    return dict(
        available=True,
        source="real rollout certified dynamic snapshot; diagnostic only",
        executed_seconds=len(pos) * cfg.dt,
        longest_bearing_seconds=best * cfg.dt,
        position_rmse_m=float(np.sqrt(np.mean(np.square(pos)))),
        rotation_rmse_rad=float(np.sqrt(np.mean(np.square(rot)))),
    )


@torch.no_grad()
def evaluate(cfg, actor=None, checkpoint=None, split="test", limit=None, output=None):
    if actor is None:
        d = torch.load(checkpoint, map_location=cfg.device, weights_only=False)
        check_checkpoint(d)
        actor = Actor(cfg.hidden, cfg.history, cfg.future_frames).to(cfg.device)
        actor.load_state_dict(d["actor"])
    lib = MotionLibrary(cfg.paths.cache, split, cfg.object_id, cfg.device, cfg.correct_approach)
    was_training = actor.training
    actor.eval()
    reward = Rewards()
    reports = []
    if split == "train" and limit is None:
        limit = 100
    for oid in sorted(lib.object_ids):
        runner = Runner(cfg, lib, oid, 1)
        try:
            for i, c in enumerate(lib.clips):
                if c["object_id"] != oid or (limit is not None and len(reports) >= limit):
                    continue
                ids = torch.tensor([i], device=cfg.device)
                runner.reset(torch.tensor([0], device=cfg.device), start_frame=0, clip_ids=ids)
                initial = runner.env.state()[0].cpu().numpy().copy()
                max_steps = int(
                    max(len(c["states"]), len(c["approach_states"]))
                    + (cfg.grasp_timeout + cfg.hold_seconds) / cfg.dt
                )
                pos = []
                angles = []
                raw_pos = []
                raw_angle = []
                scores = []
                trace = []
                memories = []
                labels = []
                continuous = 0
                longest = 0
                goal_hold = 0
                opposed = 0
                failed = False
                complete = False
                events = {}
                ever_lifted = False
                first_normal_speed = None
                action_saturation = []
                carry_start = None
                for t in range(max_steps):
                    s = runner.env.state()
                    m = runner.task.clone()
                    ref = lib.reference(ids, m, 1)
                    goals = future_goals(lib, s, ids, m, cfg.future_frames)
                    a = policy_action(actor, s, runner.history, goals, runner.geometry, ref, task=m)
                    action_saturation.append((a[0, 6:].abs() > 0.95).float().cpu().numpy())
                    nxt, info = runner.env.step(a)
                    info["dt"] = cfg.dt
                    runner.advance(nxt, info)
                    rr, terms = reward(nxt, a, ref, runner.task, runner.geometry, info, s[:, st.PA],
                                       before=s, previous_info=runner.last_info)
                    for key in ("normal_load", "impulse", "slip", "clearance"):
                        runner.last_info[key] = info[key].clone()
                    bearing = bool(bearing_certificate(info, cfg.lift_clearance, cfg.max_slip)[0])
                    continuous = continuous + 1 if bearing else 0
                    longest = max(longest, continuous)
                    if carry_start is None and continuous >= cfg.certify_steps:
                        carry_start = runner.env.snapshot()
                        carry_start.update(
                            task=runner.task.clone(),
                            history=runner.history.clone(),
                            clip=ids.clone(),
                        )
                    pe = float((nxt[:, st.OP] - ref["states"][:, st.OP]).norm())
                    re = float(log(mul(conj(ref["states"][:, st.OQ]), nxt[:, st.OQ])).norm())
                    raw = lib.at(ids, torch.tensor([t + 1], device=cfg.device))["states"]
                    pos.append(pe)
                    angles.append(re)
                    raw_pos.append(float((nxt[:, st.OP] - raw[:, st.OP]).norm()))
                    raw_angle.append(float(log(mul(conj(raw[:, st.OQ]), nxt[:, st.OQ])).norm()))
                    scores.append(float(rr))
                    trace.append(nxt[0].cpu().numpy())
                    memories.append(runner.task[0].cpu().numpy())
                    labels.append(
                        {k: v[0].cpu().numpy() for k, v in info.items() if torch.is_tensor(v)}
                    )
                    simultaneous = float(info["opposed"][0]) > 0.5
                    opposed += int(simultaneous)
                    conditions = dict(
                        contact=float(info["contacts"][0, :6].max()) > 0,
                        opposed_clamp=simultaneous,
                        table_unloaded=(
                            simultaneous
                            and
                            float(info["impulse"][0, 6, 2])
                            < 0.15 * float(info["weight"][0]) * cfg.dt
                            and float(info["impulse"][0, :6, 2].sum())
                            > 0.45 * float(info["weight"][0]) * cfg.dt
                        ),
                        valid_lift=bearing,
                        certified_012s=continuous >= cfg.certify_steps,
                        transport=float(runner.task[0, 1]) > 0.5,
                    )
                    for name, hit in conditions.items():
                        if hit and name not in events:
                            events[name] = (t + 1) * cfg.dt
                    if conditions["contact"] and first_normal_speed is None:
                        first_normal_speed = float(info["normal_speed"][0, :6].max())
                    if bearing:
                        ever_lifted = True
                    if ever_lifted and not bearing and info["clearance"][0] < 0.003:
                        events.setdefault("drop", (t + 1) * cfg.dt)
                    at_end = float(runner.task[0, TAU]) >= len(c["states"]) - 1 - 0.05
                    goal_hold = (
                        goal_hold + 1 if (at_end and bearing and pe < 0.04 and re < 0.4) else 0
                    )
                    complete = goal_hold * cfg.dt >= cfg.hold_seconds
                    failed = bool(failure(nxt, clearance=info["clearance"])[0] | ~info["valid"][0])
                    if failed:
                        events.setdefault("failure", (t + 1) * cfg.dt)
                    if failed or complete or bool(runner.timeout()[0]):
                        break
                grasp = longest * cfg.dt >= cfg.hold_seconds
                legacy = legacy_pose_threshold_success(failed, raw_pos, raw_angle)
                report = dict(
                    clip=lib.paths[i],
                    object_id=oid,
                    start_source="static_tabletop",
                    failed=failed,
                    executed=len(trace),
                    planned=max_steps,
                    executed_seconds=len(trace) * cfg.dt,
                    success=complete,
                    grasp_2s_success=grasp,
                    transport_success=complete,
                    longest_bearing_seconds=longest * cfg.dt,
                    terminal_goal_hold_seconds=goal_hold * cfg.dt,
                    object_position_rmse=float(np.sqrt(np.mean(np.square(pos)))),
                    object_rotation_rmse=float(np.sqrt(np.mean(np.square(angles)))),
                    original_trajectory_position_rmse=float(np.sqrt(np.mean(np.square(raw_pos)))),
                    original_trajectory_rotation_rmse=float(np.sqrt(np.mean(np.square(raw_angle)))),
                    legacy_pose_threshold_success=legacy,
                    normalized_return=sum(scores) / max_steps,
                    opposed_contact_fraction=opposed / max(1, len(trace)),
                    events=events,
                    first_contact_normal_speed_mps=first_normal_speed,
                    object_effect_spatial_modified=False,
                    final_clock_frames=float(runner.task[0, TAU]),
                    finger_action_saturation=np.mean(action_saturation, axis=0).tolist(),
                    failure_reason=("invalid_physics" if failed else
                                    "timeout_without_opposition" if "opposed_clamp" not in events else
                                    "timeout_without_unloading" if "table_unloaded" not in events else
                                    "timeout_without_012s_bearing" if "certified_012s" not in events else
                                    "lost_bearing_or_transport" if not complete else "success"),
                )
                report["carry_start_diagnostic"] = carry_diagnostic(cfg, runner, actor, carry_start)
                if labels:
                    report["mean_slip_mps"] = float(np.mean([x["slip"][:6].mean() for x in labels]))
                    report["enclosure_fraction"] = float(np.mean(np.array(memories)[:, 0] > 0.5))
                reports.append(report)
                if output:
                    out = Path(output)
                    out.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        out / f"rollout_{i:04d}.npz",
                        states=np.array(trace),
                        initial_state=initial,
                        reference=c["states"].cpu().numpy(),
                        tasks=np.array(memories),
                        weights=stage_weights(torch.tensor(np.array(memories))).numpy(),
                        **{k: np.stack([x[k] for x in labels]) for k in labels[0]},
                    )
        finally:
            runner.env.close()
    actor.train(was_training)
    return dict(
        split=split,
        requested_limit=limit,
        evaluated_clips=len(reports),
        available_clips=len(lib.clips),
        clips=reports,
        success_rate=float(np.mean([r["success"] for r in reports])),
        grasp_2s_success_rate=float(np.mean([r["grasp_2s_success"] for r in reports])),
        transport_success_rate=float(np.mean([r["transport_success"] for r in reports])),
        legacy_pose_threshold_success_rate=float(
            np.mean([r["legacy_pose_threshold_success"] for r in reports])
        ),
        failure_rate=float(np.mean([r["failed"] for r in reports])),
        first_contact_rate=float(np.mean(["contact" in r["events"] for r in reports])),
        opposed_load_rate=float(np.mean(["opposed_clamp" in r["events"] for r in reports])),
        table_unload_rate=float(np.mean(["table_unloaded" in r["events"] for r in reports])),
        bearing_012s_rate=float(np.mean(["certified_012s" in r["events"] for r in reports])),
        finger_action_saturation=np.mean([r["finger_action_saturation"] for r in reports], axis=0).tolist(),
        certification=dict(
            lift_clearance_m=cfg.lift_clearance,
            max_slip_mps=cfg.max_slip,
            hold_seconds=cfg.hold_seconds,
            same_substep_opposition_fraction=0.5,
        ),
    )
