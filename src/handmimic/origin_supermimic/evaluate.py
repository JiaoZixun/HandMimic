"""Appendix F deterministic first-frame coverage, once per clip, no 10 s timeout."""

from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import torch
from .core import Policy, observation, flatten_history, reward, terminated, termination_features
from .data import Library
from .env import make_scene
from .runner import Runner
from ..rotations import log, mul, conj


def evaluate(cfg, checkpoint, output, splits=("train", "val", "test")):
    out = Path(output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"evaluation output is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    cfg = replace(cfg, num_envs=1)
    pack = torch.load(checkpoint, map_location=cfg.device, weights_only=False)
    if pack.get("format") != "origin-supermimic-v1":
        raise ValueError("not an origin-supermimic checkpoint")
    actor = Policy(cfg.history, cfg.future_frames).to(cfg.device)
    actor.load_state_dict(pack["actor"])
    actor.eval()
    scene = make_scene(cfg.scene, out / "tracking_scene.xml")
    reports = {}
    for split in splits:
        lib = Library(cfg, split)
        runner = Runner(cfg, lib, scene, evaluation=True)
        rows = []
        try:
            with torch.no_grad():
                for ci, source in enumerate(lib.sources):
                    frames = lib.starts[ci : ci + 1]
                    runner.reset(runner.ids, frames)
                    length = int(lib.lengths[ci])
                    total, root_pos, root_ori, body_pos = 0.0, [], [], []
                    term_sums = {}
                    states, actions = [runner.env.state()[0].cpu().numpy()], []
                    failed, fail_reason = False, None
                    for t in range(length):
                        frame = frames + t
                        a = actor(
                            flatten_history(runner.hist), lib.window(frame, cfg.future_frames)
                        )
                        sn = runner.env.step(a)  # deterministic, no noise
                        ref = lib.states[frame]
                        terms = reward(sn, a, runner.prev, ref, lib.fk, lib.ref_bodies(frame))
                        total += float(sum(terms.values())[0])
                        for k, v in terms.items():
                            term_sums[k] = term_sums.get(k, 0.0) + float(v[0])
                        e = termination_features(sn, ref).abs()[0]
                        root_pos.append(float((sn[:, :3] - ref[:, :3]).norm(dim=-1)))
                        root_ori.append(float(log(mul(conj(ref[:, 3:7]), sn[:, 3:7])).norm(dim=-1)))
                        body_pos.append(
                            float((lib.fk(sn)[0] - lib.ref_bodies(frame)[0]).norm(dim=-1).mean())
                        )
                        states.append(sn[0].cpu().numpy())
                        actions.append(a[0].cpu().numpy())
                        if terminated(sn, ref)[0]:
                            failed = True
                            fail_reason = "root_height" if e[0] > 0.25 else "root_tilt"
                            break
                        obs = observation(sn, a, runner.env.xi, noise=False)
                        runner.hist = torch.cat((runner.hist[1:], obs[None]), 0)
                        runner.prev.copy_(a)
                    steps = len(actions)
                    row = dict(
                        source=source,
                        failed=failed,
                        failure_reason=fail_reason,
                        fail_step=steps if failed else None,
                        executed_steps=steps,
                        reference_frames=length,
                        return_undiscounted=total,
                        normalized_return=total / (0.1 * length),
                        normalized_return_executed=total / (0.1 * steps),
                        root_position_error_m=float(np.mean(root_pos)),
                        root_orientation_error_rad=float(np.mean(root_ori)),
                        body_position_error_m=float(np.mean(body_pos)),
                        reward_terms=term_sums,
                    )
                    rows.append(row)
                    path = out / split
                    path.mkdir(exist_ok=True)
                    np.savez_compressed(
                        path / (source.replace("/", "__") + ".npz"),
                        states=np.array(states),
                        actions=np.array(actions),
                        reference=lib.states[frames[0] : frames[0] + steps].cpu().numpy(),
                        dt=cfg.dt,
                    )
                    print(json.dumps(dict(split=split, **row)), flush=True)
        finally:
            runner.env.close()
        reports[split] = dict(
            num_clips=len(rows),
            num_failed=sum(r["failed"] for r in rows),
            mean_normalized_return=float(np.mean([r["normalized_return"] for r in rows])),
            mean_executed_normalized_return=float(
                np.mean([r["normalized_return_executed"] for r in rows])
            ),
            clips=rows,
        )
    report = dict(
        protocol="Appendix F; every clip once from frame zero; no noise/DR/10s cap",
        checkpoint=str(checkpoint),
        training_iteration=pack["iteration"],
        git_revision=pack["provenance"]["git_revision"],
        status="completed",
        splits=reports,
        return_denominators=dict(
            normalized_return=".1 * reference_frames (paper full-motion interpretation)",
            normalized_return_executed=".1 * executed_steps (public reproduction auxiliary)",
        ),
    )
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    lines = [
        "# Original SuperMimic evaluation",
        "",
        report["protocol"],
        "",
        "| Split | Clips | Failed | Normalized full-motion return | Executed-step return (auxiliary) |",
        "|---|---:|---:|---:|---:|",
    ]
    for split, r in reports.items():
        lines.append(
            f"| {split} | {r['num_clips']} | {r['num_failed']} | {r['mean_normalized_return']:.6f} | {r['mean_executed_normalized_return']:.6f} |"
        )
    (out / "EVALUATION.md").write_text("\n".join(lines) + "\n")
    return report
