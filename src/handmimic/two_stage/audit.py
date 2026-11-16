"""Equal-snapshot release/reward branches; no learned policy update."""

from copy import deepcopy
import json
from pathlib import Path

import torch

from ..models import state as st
from ..models.endpoint_policy import DRIVE_UPPER, limit_targets, targets_to_action
from .library import ContactLibrary
from .surface import FunctionalSurface
from .env import TwoStageEnv
from .runner import HandoverPool
from .task import (
    STAGE,
    COMMON,
    RELEASE_TIME,
    MAX_HOLD,
    update_task,
    release_strength,
    transition_reward,
)


@torch.no_grad()
def release_audit(cfg, output):
    lib = ContactLibrary(cfg, "train")
    pool = HandoverPool.load(cfg.handover_pool, lib, cfg)
    surface = FunctionalSurface(cfg.cache).to(cfg.device)
    n = min(cfg.validation_pairs, len(pool))
    torch.manual_seed(cfg.seed)
    snap = pool.sample(n)
    names = ("wait", "push_roll", "close", "close_lift")
    result = {}
    for mode in ("direct", "decay"):
        branch_cfg = deepcopy(cfg)
        branch_cfg.release_mode = mode
        env = TwoStageEnv(lib.object_dir / "scene.xml", branch_cfg, n * len(names))
        try:
            expanded = {k: v.repeat(len(names), *([1] * (v.ndim - 1))) for k, v in snap.items()}
            env.restore(expanded)
            ids = expanded["clip"]
            task = expanded["task"].clone()
            task[:, STAGE] = 1
            task[:, RELEASE_TIME] = 0
            task[:, COMMON] = 0
            env.set_mode(False, strength=release_strength(task, branch_cfg))
            env.region_reader.patches.copy_(lib.patches[ids])
            total = torch.zeros(n * len(names), device=cfg.device)
            max_jump = total.clone()
            work = total.clone()
            peak_force = total.clone()
            peak_torque = total.clone()
            state = env.state()
            alive = torch.ones_like(total)
            # Inspect the complete release, plus at least 0.12 s of zero assistance.
            steps = int((cfg.assistance_seconds + max(0.3, cfg.certify_seconds)) / cfg.dt)
            for t in range(steps):
                target = state[:, 50:63].clone()
                target[n : 2 * n, 0] += 0.003
                target[2 * n :, 7:] = torch.minimum(
                    target[2 * n :, 7:] + 0.015, state.new_tensor(DRIVE_UPPER)
                )
                if t >= steps // 3:
                    target[3 * n :, 2] += 0.002
                target = limit_targets(state, target, state.new_ones(len(state)))
                env.set_mode(False, strength=release_strength(task, branch_cfg))
                after, info = env.step_targets(target, targets_to_action(state, target))
                nt, events = update_task(state, after, task, info, lib, ids, branch_cfg)
                reward, _ = transition_reward(
                    surface,
                    state,
                    after,
                    task,
                    nt,
                    info,
                    events,
                    lib.patches[ids],
                    lib.confidence[ids],
                    branch_cfg,
                )
                total += cfg.gamma**t * alive * reward
                nt = torch.where(alive[:, None].bool(), nt, task)
                max_jump = torch.maximum(max_jump, (after[:, st.OV] - state[:, st.OV]).norm(dim=-1))
                work += info["assistance_work"] * alive
                peak_force = torch.maximum(
                    peak_force, info["assistance_wrench"][:, :3].norm(dim=-1)
                )
                peak_torque = torch.maximum(
                    peak_torque, info["assistance_wrench"][:, 3:].norm(dim=-1)
                )
                alive *= ~events["terminated"]
                state, task = after, nt
            branches = {}
            for index, name in enumerate(names):
                rows = slice(index * n, (index + 1) * n)
                branches[name] = dict(
                    source_ids=[lib.names[int(i)] for i in ids[rows]],
                    returns=total[rows].tolist(),
                    zero_assistance_max_hold=task[rows, MAX_HOLD].tolist(),
                    short_bearing=(task[rows, MAX_HOLD] >= cfg.certify_seconds).tolist(),
                    max_velocity_jump=max_jump[rows].tolist(),
                    assistance_work_J=work[rows].tolist(),
                    peak_assistance_force_N=peak_force[rows].tolist(),
                    peak_assistance_torque_Nm=peak_torque[rows].tolist(),
                )
            result[mode] = branches
        finally:
            env.close()
    report = dict(
        protocol="same actual A handovers; identical branch budget; real simulator return",
        physics_measured=True,
        policy_updated=False,
        results=result,
    )
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, indent=2))
    return report
