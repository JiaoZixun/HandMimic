"""Replay cached retargets with a free object; no policy, fitting, or object pose forcing."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from .envs.physics import HandObjectEnv
from .models import state as st
from .rotations import apply, conj, log, mul
from .starts import bearing_certificate


def first_sustained(mask, frames=5):
    mask = np.asarray(mask, dtype=bool)
    if len(mask) < frames:
        return None
    found = np.flatnonzero(np.convolve(mask.astype(int), np.ones(frames, int), "valid") == frames)
    return int(found[0]) if len(found) else None


def split_phases(states, contacts, dt, source_start=0):
    """Monotonic boundaries from human contact hints and measured object lift, not robot fit."""
    window = max(1, int(np.ceil(0.1 / dt)))
    lift = first_sustained(states[:, st.OP][:, 2] - states[0, st.OP][2] > 0.025, window)
    touch = first_sustained(contacts.max(-1) > 0.4, window)
    if lift is None or touch is None or touch > lift:
        raise ValueError(f"cannot identify ordered contact/lift boundaries: {touch=}, {lift=}")
    bounds = (0, touch, lift, len(states))
    phases = {}
    for name, start, end in zip(("approach", "grasp", "transport"), bounds[:-1], bounds[1:]):
        phases[name] = dict(start_frame=start, end_frame_exclusive=end, frames=end - start,
                            duration_s=(end - start) * dt,
                            source_start_s=source_start / 30 + start * dt,
                            source_end_exclusive_s=source_start / 30 + end * dt)
    return phases


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def longest_run(mask):
    best = current = 0
    for active in mask:
        current = current + 1 if active else 0
        best = max(best, current)
    return best


def playback_frames(clip, protocol, hold_seconds=2.0):
    count = len(clip["states"])
    if protocol == "full":
        return np.arange(count)
    if protocol == "transport_only":
        return np.arange(clip["phases"]["transport"]["start_frame"], count)
    if protocol == "reverse_full":
        return np.arange(count - 1, -1, -1)
    if protocol == "final_hold":
        return np.full(int(np.ceil(hold_seconds / clip["dt"])) + 1, count - 1)
    raise ValueError(f"unknown playback protocol: {protocol}")


def summarize(clip, protocol, frames, arrays, reset_clearance, expected_frames=None):
    dt = clip["dt"]
    transport = clip["phases"]["transport"]["start_frame"]
    ref = clip["states"][frames]
    actual = torch.from_numpy(arrays["states"])
    reference = torch.from_numpy(ref)
    position_error = (actual[:, st.OP] - reference[:, st.OP]).norm(dim=-1).numpy()
    wrist_error = (actual[:, st.WP] - reference[:, st.WP]).norm(dim=-1).numpy()
    rotation_error = log(mul(conj(reference[:, st.OQ]), actual[:, st.OQ])).norm(dim=-1).numpy()
    local_actual = apply(conj(actual[:, st.WQ]), actual[:, st.OP] - actual[:, st.WP])
    local_ref = apply(conj(reference[:, st.WQ]), reference[:, st.OP] - reference[:, st.WP])
    relative_error = (local_actual - local_ref).norm(dim=-1).numpy()
    # Correct for actual wrist tracking: detect downward slip relative to the
    # demonstration's hand/object relation, rather than intentional wrist lowering.
    expected_carried_position = actual[:, st.WP] + apply(actual[:, st.WQ], local_ref)
    downward_error = (expected_carried_position[:, 2] - actual[:, st.OP][:, 2]).numpy()
    # The reset frame has no measured force interval; score post-step frames only.
    stage3 = (frames >= transport) & (np.arange(len(frames)) > 0)
    weight = arrays["weight"]
    hand_loaded = arrays["normal_load"][:, :6].sum(-1) > 0.02 * weight
    airborne = (arrays["clearance"] > 0.005) & (arrays["table_support_ratio"] < 0.15)
    carried = arrays["valid"] & airborne & hand_loaded
    follows = carried & (position_error < 0.05) & (relative_error < 0.05)
    if expected_frames is None:
        expected_frames = playback_frames(clip, protocol)
    total = int(((expected_frames >= transport) & (np.arange(len(expected_frames)) > 0)).sum())
    count = int(stage3.sum())
    eligible = total * dt >= 0.2
    good = follows[stage3]
    carried_count = int(carried[stage3].sum())
    coverage = int(good.sum()) / max(1, total)
    success = (count == total and eligible and bool(good[-1])
               and coverage >= 0.9 and longest_run(~good) * dt < 0.1)
    loss = first_sustained(~carried[stage3], max(1, int(np.ceil(0.1 / dt))))
    ground = first_sustained(~airborne[stage3], max(1, int(np.ceil(0.1 / dt))))
    stage_frames = frames[stage3]
    stage_steps = np.flatnonzero(stage3)
    sustained_frames = max(1, int(np.ceil(0.1 / dt)))
    supportive = carried & (arrays["hand_support_ratio"] > 0.45)

    def event(mask):
        start = first_sustained(mask[1:], sustained_frames)
        if start is None:
            return None
        step = start + 1
        return dict(elapsed_s=step * dt, confirmation_elapsed_s=(step + sustained_frames - 1) * dt,
                    source_frame=int(frames[step]), in_stage3=bool(frames[step] >= transport))

    loss_event = event(~supportive)
    slip_event = event(downward_error > 0.02)
    drop_condition = (downward_error > 0.02) & ~supportive
    drop_event = event(drop_condition & stage3)
    release_event = event(drop_condition & ~stage3)
    table_event = event(arrays["table_support_ratio"] > 0.15)
    if not arrays["valid"].all():
        reason = "invalid_simulation"
    elif not eligible:
        reason = "insufficient_transport_duration"
    elif success:
        reason = "carried_and_followed"
    elif carried_count == 0:
        reason = "never_established_transport_support"
    elif ground is not None:
        reason = "returned_to_table_or_lost_clearance"
    elif loss is not None:
        reason = "lost_hand_support"
    else:
        reason = "object_did_not_follow_reference"

    def mean(x):
        return float(np.mean(x[stage3])) if count else None

    per_phase = {}
    for name, phase in clip["phases"].items():
        take = ((frames >= phase["start_frame"]) & (frames < phase["end_frame_exclusive"])
                & (np.arange(len(frames)) > 0))
        per_phase[name] = dict(executed_steps=int(take.sum()),
                               contact_fraction=float(hand_loaded[take].mean()) if take.any() else None,
                               bearing_fraction=float(arrays["bearing"][take].mean()) if take.any() else None)
    result = dict(
        protocol=protocol, source=clip["source"], split=clip["split"],
        reference=str(clip["path"]), reference_sha256=clip["sha256"],
        object_id=clip["object_id"], dt=dt, phases=clip["phases"],
        reset_frame=int(frames[0]), reset_min_hand_collision_distance_m=reset_clearance,
        reset_penetrates_over_1mm=reset_clearance < -0.001,
        expected_transport_steps=total, executed_transport_steps=count,
        transport_duration_eligible=eligible,
        transport_all_frames_carried=bool(count == total and carried[stage3].all()),
        continuous_carry_at_least_02s=bool(eligible and count == total and carried[stage3].all()),
        valid_transport_steps=int(arrays["valid"][stage3].sum()),
        carried_and_followed=bool(success), failure_reason=reason,
        transport_follow_fraction=coverage,
        transport_carried_fraction=carried_count / max(1, total),
        transport_bearing_fraction=int(arrays["bearing"][stage3].sum()) / max(1, total),
        transport_contact_fraction=mean(hand_loaded),
        transport_airborne_fraction=mean(airborne),
        transport_object_position_rmse_m=float(np.sqrt(np.mean(position_error[stage3] ** 2))),
        transport_wrist_position_rmse_m=float(np.sqrt(np.mean(wrist_error[stage3] ** 2))),
        transport_object_rotation_mean_rad=mean(rotation_error),
        transport_hand_object_relative_error_mean_m=mean(relative_error),
        transport_mean_upward_hand_force_over_weight=mean(arrays["hand_support_ratio"]),
        transport_mean_table_force_over_weight=mean(arrays["table_support_ratio"]),
        transport_max_penetration_m=float(arrays["penetration"][stage3].max()) if count else None,
        first_sustained_support_loss_frame=int(stage_frames[loss]) if loss is not None else None,
        first_sustained_support_loss_elapsed_s=float(stage_steps[loss] * dt) if loss is not None else None,
        first_sustained_ground_return_frame=int(stage_frames[ground]) if ground is not None else None,
        longest_certified_bearing_s=longest_run(arrays["bearing"][stage3]) * dt,
        initial_support_established_within_01s=bool(supportive[1:1 + sustained_frames].any()),
        support_loss_event=loss_event,
        downward_slip_event=slip_event,
        drop_event=drop_event,
        post_stage3_release_event=release_event if protocol == "reverse_full" else None,
        table_contact_event=table_event,
        time_to_drop_s=drop_event["elapsed_s"] if drop_event else None,
        drop_time_right_censored=drop_event is None,
        observation_duration_s=(len(frames) - 1) * dt,
        transport_observation_duration_s=count * dt,
        phases_observed=per_phase,
    )
    if count:
        start = max(0, np.flatnonzero(stage3)[0] - 1)
        end = int(np.flatnonzero(stage3)[-1])
        delta = (actual[end, st.OP] - actual[start, st.OP]).numpy()
        wrist_delta = (actual[end, st.WP] - actual[start, st.WP]).numpy()
        expected = ref[end, st.OP] - ref[start, st.OP]
        result.update(
            transport_object_net_motion_m=delta.tolist(),
            transport_wrist_net_motion_m=wrist_delta.tolist(),
            transport_hand_object_motion_cosine=float(np.dot(delta, wrist_delta) /
                max(1e-8, np.linalg.norm(delta) * np.linalg.norm(wrist_delta))),
            transport_reference_net_motion_m=expected.tolist(),
            transport_final_object_error_m=float(position_error[end]),
            transport_final_clearance_m=float(arrays["clearance"][end]),
        )
    arrays.update(reference=ref, source_frames=frames, object_position_error=position_error,
                  wrist_position_error=wrist_error, hand_object_relative_error=relative_error,
                  carried=carried, follows=follows, transport_mask=stage3,
                  downward_hand_relative_error=downward_error, supportive=supportive)
    return result


@torch.no_grad()
def replay_group(clips, args):
    modes = ("reverse_full", "final_hold") if args.direction == "reverse" else ("full", "transport_only")
    jobs = [(c, mode, playback_frames(c, mode, args.hold_seconds))
            for c in clips for mode in modes]
    scene = args.cache / "objects" / str(clips[0]["object_id"]) / "scene.xml"
    env = HandObjectEnv(scene, len(jobs), args.backend, args.device,
                        dt=clips[0]["dt"], substeps=args.substeps)
    output = []
    try:
        initial = torch.tensor(np.stack([c["states"][frames[0]] for c, _, frames in jobs]),
                               device=args.device)
        reset_distances = [env.reset_clearance(s, hand_only=True) for s in initial]
        env.reset(initial)
        n = len(jobs)
        horizon = max(len(frames) for _, _, frames in jobs)
        references = torch.tensor(np.stack([
            np.stack([c["states"][frames[min(t, len(frames) - 1)]] for c, _, frames in jobs])
            for t in range(horizon)]), device=args.device)
        actions = torch.zeros(n, st.ACTION_DIM, device=args.device)
        history = {"states": [env.state().cpu()], "clearance": [env.clearance(initial).cpu()]}
        # No forces are measured at initialization; keep the same array indexing.
        shapes = dict(valid=(), normal_load=(7,), impulse=(7, 3), opposed=(), slip=(7,),
                      penetration=(), bearing=(), weight=(), hand_support_ratio=(), table_support_ratio=())
        for key, shape in shapes.items():
            history[key] = [torch.zeros((n, *shape), dtype=torch.bool if key in ("valid", "bearing")
                                        else torch.float32)]
        history["valid"][0].fill_(True)
        history["weight"][0].copy_((env.context[:, 0] * 9.81).cpu())
        ended_at = [len(frames) for _, _, frames in jobs]
        active = torch.ones(n, dtype=torch.bool, device=args.device)
        drives = st.DRIVES.to(args.device)
        for t in range(1, horizon):
            ref = references[t]
            targets = torch.cat((ref[:, st.WP], ref[:, st.WQ], ref[:, st.Q][:, drives]), -1)
            state, info = env.step(actions, targets=targets)
            info["dt"] = env.dt
            info["bearing"] = bearing_certificate(info)
            denom = info["weight"] * env.dt
            info["hand_support_ratio"] = info["impulse"][:, :6, 2].sum(-1) / denom
            info["table_support_ratio"] = info["impulse"][:, 6, 2] / denom
            history["states"].append(state.cpu())
            history["clearance"].append(info["clearance"].cpu())
            for key in shapes:
                history[key].append(info[key].cpu())
            invalid = active & ~info["valid"]
            if invalid.any():
                ids = invalid.nonzero().flatten()
                for i in ids.tolist():
                    ended_at[i] = min(ended_at[i], t + 1)
                active[ids] = False
                env.reset(initial[ids], ids)
            if t % 25 == 0:
                print(f"Replay {t}/{horizon - 1} control steps ({n} parallel worlds)", flush=True)
        history = {k: torch.stack(v).numpy() for k, v in history.items()}
        for i, (clip, mode, schedule) in enumerate(jobs):
            arrays = {k: v[:ended_at[i], i].copy() for k, v in history.items()}
            frames = schedule[:ended_at[i]]
            result = summarize(clip, mode, frames, arrays, reset_distances[i], schedule)
            filename = f"{clip['split']}__{clip['path'].stem}__{mode}.npz"
            np.savez_compressed(args.output / filename, **arrays)
            result["rollout"] = filename
            output.append(result)
    finally:
        env.close()
    return output


def aggregate(results):
    expected = sum(r["expected_transport_steps"] for r in results)
    drop_times = [r["time_to_drop_s"] for r in results if r["time_to_drop_s"] is not None]
    return dict(sequences=len(results), successes=sum(r["carried_and_followed"] for r in results),
                duration_eligible_sequences=sum(r["transport_duration_eligible"] for r in results),
                continuous_carry_sequences=sum(r["continuous_carry_at_least_02s"] for r in results),
                valid_transport_steps=sum(r["valid_transport_steps"] for r in results),
                expected_transport_steps=expected,
                penetrating_initializations=sum(r["reset_penetrates_over_1mm"] for r in results),
                drop_latency=dict(detected=len(drop_times), right_censored=len(results) - len(drop_times),
                                  min_s=min(drop_times) if drop_times else None,
                                  median_s=float(np.median(drop_times)) if drop_times else None,
                                  max_s=max(drop_times) if drop_times else None),
                failure_reasons=dict(Counter(r["failure_reason"] for r in results)),
                frame_weighted_follow_fraction=sum(r["transport_follow_fraction"] *
                    r["expected_transport_steps"] for r in results) / max(1, expected),
                frame_weighted_bearing_fraction=sum(r["transport_bearing_fraction"] *
                    r["expected_transport_steps"] for r in results) / max(1, expected),
                median_object_position_rmse_m=float(np.median([
                    r["transport_object_position_rmse_m"] for r in results])),
                median_wrist_position_rmse_m=float(np.median([
                    r["transport_wrist_position_rmse_m"] for r in results])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/dexycb"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("native", "warp"), default="warp")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--substeps", type=int, default=10)
    parser.add_argument("--direction", choices=("forward", "reverse"), default="forward")
    parser.add_argument("--hold-seconds", type=float, default=2.0)
    args = parser.parse_args()
    if args.hold_seconds <= 0:
        parser.error("--hold-seconds must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    started = time.time()
    groups = defaultdict(list)
    excluded = []
    for split in ("train", "val", "test"):
        for path in sorted((args.cache / split).glob("*.npz")):
            try:
                with np.load(path, allow_pickle=False) as data:
                    states = data["states"].copy()
                    dt = float(data["dt"])
                    phases = split_phases(states, data["contacts"], dt, int(data["source_start"]))
                    clip = dict(states=states, dt=dt, phases=phases, path=path, split=split,
                                object_id=int(data["object_id"]), source=str(data["source"]),
                                sha256=sha256(path))
                groups[clip["object_id"], dt].append(clip)
            except ValueError as error:
                excluded.append(dict(path=str(path), reason=str(error)))
    if not groups:
        raise RuntimeError("no eligible cached sequences")
    results = []
    for clips in groups.values():
        results.extend(replay_group(clips, args))
    modes = ("reverse_full", "final_hold") if args.direction == "reverse" else ("full", "transport_only")
    summary = {mode: aggregate([r for r in results if r["protocol"] == mode]) for mode in modes}
    summary["by_split"] = {split: {mode: aggregate([
        r for r in results if r["split"] == split and r["protocol"] == mode])
        for mode in modes}
        for split in ("train", "val", "test") if any(r["split"] == split for r in results)}
    tracked = subprocess.check_output(["git", "ls-files", "src/handmimic", "assets/robots"], text=True).splitlines()
    report = dict(
        completed=True, elapsed_seconds=time.time() - started, backend=args.backend,
        device=args.device, substeps=args.substeps, excluded=excluded, summary=summary, clips=results,
        protocol=dict(
            direction=args.direction,
            hold_seconds=args.hold_seconds,
            frame_order="reverse_full: N-1, N-2, ..., 0; final_hold: N-1 repeated; physics advances by positive dt",
            controls="absolute retarget wrist pose + six drive joint targets; existing finite PD/force limits",
            object="free dynamics throughout replay; observed pose written only at reset; no weld or external object wrench",
            initialization="raw retarget poses, zero velocities, no collision repair or settling",
            phases="first 0.1s of human contact confidence >0.4; then first 0.1s of measured object origin lift >25mm",
            success="at least 0.2s available; >=90% post-step transport frames valid, >5mm table clearance, table impulse <15% weight impulse, loaded hand contact, <5cm object position and hand-relative errors; final frame passes; no failure run >=0.1s",
            strict_bearing="existing bearing_certificate, reported separately; not required for follows metric",
            drop="within stage 3: downward displacement >2cm from reference hand-object relation AND failure of support condition (valid, clearance>5mm, table impulse<15% weight impulse, hand normal load>2% weight, upward hand impulse>45% weight impulse); both persist >=0.1s; onset and confirmation times are separate; reverse releases after stage 3 are separate",
            limitation="transport_only starts from a kinematic retarget pose, which may penetrate; it does not certify a dynamically attainable grasp"),
        provenance=dict(git_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            gpu_name=torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None,
            git_status=subprocess.check_output(["git", "status", "--short"], text=True),
            source_sha256={p: sha256(p) for p in tracked if Path(p).is_file()},
            checker_sha256=sha256(__file__),
            scene_sha256={str(args.cache / "objects" / str(oid) / "scene.xml"):
                sha256(args.cache / "objects" / str(oid) / "scene.xml") for oid, _ in groups},
            torch_version=torch.__version__, cuda_version=torch.version.cuda))
    (args.output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
