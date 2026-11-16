"""Remote-start, free-object, zero-assistance reporting with explicit denominators."""

from collections import Counter
import json
from pathlib import Path

import torch

from .library import ContactLibrary
from .surface import FunctionalSurface
from .runner import TwoStageRunner
from .task import MAX_HOLD, PROGRESS, outcome
from .train import load_policy


def summarize(records, cfg):
    outcomes = Counter(r["outcome"] for r in records)
    count = len(records)
    return dict(
        episodes=count,
        valid_handovers=sum(r["handover"] for r in records),
        handover_rate=sum(r["handover"] for r in records) / max(count, 1),
        short_bearing_rate=sum(r["max_hold"] + 1e-6 >= cfg.certify_seconds for r in records)
        / max(count, 1),
        grasp_2s_rate=sum(r["max_hold"] + 1e-6 >= cfg.hold_seconds for r in records)
        / max(count, 1),
        transport_success_rate=outcomes["completed"] / max(count, 1),
        drop_rate=outcomes["dropped"] / max(count, 1),
        outcomes={
            k: outcomes[k] for k in ("never_bore", "dropped", "bore_incomplete", "completed")
        },
        mean_path_coverage=sum(r["progress"] for r in records) / max(count, 1),
    )


@torch.no_grad()
def evaluate(cfg, checkpoint, split="test", output=None):
    torch.manual_seed(cfg.seed)
    policy, saved = load_policy(checkpoint, cfg)
    if saved["config"]["stage"] != cfg.stage:
        raise ValueError("evaluation stage differs from checkpoint")
    lib = ContactLibrary(cfg, split)
    surface = FunctionalSurface(cfg.cache).to(cfg.device)
    stage_a = None
    if cfg.stage == "B":
        stage_a, _ = load_policy(cfg.stage_a_checkpoint, cfg)
    n = len(lib.names) * cfg.eval_trials
    runner = TwoStageRunner(
        cfg, lib, policy, surface, n, evaluation=True, full_episode=True, stage_a=stage_a
    )
    rows = torch.arange(n, device=cfg.device)
    runner.reset(rows, rows // cfg.eval_trials)
    active = torch.ones(n, device=cfg.device, dtype=torch.bool)
    handovers = torch.zeros_like(active)
    max_pen = torch.zeros(n, device=cfg.device)
    peak = max_pen.clone()
    slip = max_pen.clone()
    assist = max_pen.clone()
    position_error = max_pen.clone()
    rotation_error = max_pen.clone()
    observations = max_pen.clone()
    records = []
    try:
        for _ in range(int(cfg.episode_seconds / cfg.dt) + 1):
            entry, events = runner.step(reset_done=False)
            handovers |= entry["handover"] & active
            max_pen = torch.maximum(max_pen, entry["penetration"] * active)
            peak = torch.maximum(
                peak, entry["peak_load"][:, :6].amax(-1) * cfg.dt / cfg.substeps * active
            )
            slip += entry["slip"][:, :6].mean(-1) * active
            assist += entry["assistance_wrench"].abs().sum(-1) * active
            from ..models import state as st
            from ..rotations import conj, log, mul

            p, q = lib.pose(runner.ids, runner.task[:, 2].long() + 1, runner.task)
            position_error += (entry["next_state"][:, st.OP] - p).norm(dim=-1) * active
            rotation_error += log(mul(conj(q), entry["next_state"][:, st.OQ])).norm(dim=-1) * active
            observations += active
            done = (events["terminated"] | events["truncated"]) & active
            for i in torch.nonzero(done).flatten().tolist():
                t = runner.task[i]
                records.append(
                    dict(
                        source_id=lib.names[int(runner.ids[i])],
                        trial=i % cfg.eval_trials,
                        outcome=outcome(t, cfg),
                        handover=bool(handovers[i]),
                        max_hold=float(t[MAX_HOLD]),
                        progress=float(t[PROGRESS]),
                        penetration_m=float(max_pen[i]),
                        peak_impulse_Ns=float(peak[i]),
                        slip_mps=float(slip[i] / observations[i]),
                        assistance_wrench_sum=float(assist[i]),
                        position_error_m=float(position_error[i] / observations[i]),
                        rotation_error_rad=float(rotation_error[i] / observations[i]),
                        alignment="next geometric path segment; path coverage reported separately",
                        terminated=bool(events["terminated"][i]),
                        truncated=bool(events["truncated"][i]),
                    )
                )
            active &= ~done
            if not active.any():
                break
    finally:
        runner.close()
    if len(records) != n:
        raise RuntimeError("incomplete evaluation; no success report was written")
    if any(r["assistance_wrench_sum"] != 0 for r in records):
        raise RuntimeError("zero-assistance evaluation received auxiliary object force")
    result = dict(
        protocol="remote/free object/zero assistance"
        if cfg.stage == "B"
        else "remote/fixed object/stage A only",
        stage=cfg.stage,
        split=split,
        seed=cfg.seed,
        checkpoint=str(checkpoint),
        aggregate=summarize(records, cfg),
        by_source={
            name: summarize([r for r in records if r["source_id"] == name], cfg)
            for name in lib.names
        },
        episodes=records,
        physics_measured=True,
    )
    if output:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        (output / "report.json").write_text(json.dumps(result, indent=2))
    return result
