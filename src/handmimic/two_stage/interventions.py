"""Training-source, equal-snapshot interventions, excluded from PPO surrogates."""

import torch
from torch.nn import functional as F

from ..models import state as st
from ..models.endpoint_policy import DRIVE_UPPER, limit_targets, targets_to_action
from ..rotations import apply
from .env import TwoStageEnv
from .task import release_strength, update_task, transition_reward

BRANCHES = ("wait", "inward", "lateral", "open", "close_lift")


@torch.no_grad()
def collect(cfg, runner, policy, surface, n=None):
    n = min(n or cfg.validation_pairs, runner.n)
    rows = torch.randperm(runner.n, device=cfg.device)[:n]
    # Source IDs are inherited from the training runner, never from held-out val.
    ids = runner.ids[rows].repeat(len(BRANCHES))
    task = runner.task[rows].repeat(len(BRANCHES), 1)
    snap = {
        k: v.repeat(len(BRANCHES), *([1] * (v.ndim - 1)))
        for k, v in runner.env.snapshot(rows).items()
    }
    lib = runner.lib
    env = TwoStageEnv(lib.object_dir / "scene.xml", cfg, n * len(BRANCHES))
    data = []
    try:
        env.restore(snap)
        env.region_reader.patches.copy_(lib.patches[ids])
        state = env.state()
        for _ in range(cfg.wm_window):
            target = state[:, 50:63].clone()
            # Normals/positions are object-local; the shift uses the same world
            # PD and rate limits as ordinary rollout and imagination.
            patch = lib.patches[ids]
            normal = (patch[..., :, 3:6] * patch[..., :, 6:7]).sum((1, 2))
            normal = F.normalize(normal, dim=-1, eps=1e-6)
            target[n : 2 * n, :3] -= 0.001 * apply(state[n : 2 * n, st.OQ], normal[n : 2 * n])
            target[2 * n : 3 * n, 0] += 0.001
            target[3 * n : 4 * n, 7:] = (target[3 * n : 4 * n, 7:] - 0.015).clamp_min(0)
            target[4 * n :, 7:] = torch.minimum(
                target[4 * n :, 7:] + 0.015, state.new_tensor(DRIVE_UPPER)
            )
            target[4 * n :, 2] += 0.001
            target = limit_targets(state, target, state.new_ones(len(state)))
            action = targets_to_action(state, target)
            env.set_mode(env.fixed, strength=release_strength(task, cfg))
            nxt, info = env.step_targets(target, action)
            nt, events = update_task(state, nxt, task, info, lib, ids, cfg)
            reward, _ = transition_reward(
                surface,
                state,
                nxt,
                task,
                nt,
                info,
                events,
                lib.patches[ids],
                lib.confidence[ids],
                cfg,
            )
            record = dict(
                state=state,
                next_state=nxt,
                action=action,
                targets=target,
                task=task,
                next_task=nt,
                context=env.context.clone(),
                ids=ids,
                bearing=events["bearing"],
                reward=reward,
            )
            for key in (
                "surface_load",
                "normal_load",
                "impulse",
                "angular_impulse",
                "relative_contact_speed",
                "penetration",
                "self_collision_load",
                "peak_load",
                "target_common_fraction",
                "surface_common_fraction",
                "slip",
                "contacts",
            ):
                record[key] = info[key].clone()
            data.append(record)
            state, task = nxt, nt
    finally:
        env.close()
    return {k: torch.stack([r[k] for r in data]) for k in data[0]}


def paired_loss(world, batch, library):
    state = batch["state"][0]
    ids = batch["ids"][0]
    for t in range(len(batch["state"])):
        state, _ = world.step(
            state,
            batch["action"][t],
            batch["targets"][t],
            batch["context"][t],
            library.geometry.expand(len(state), -1),
            batch["task"][t],
            library.patches[ids],
            library.confidence[ids],
        )
    # Match *differences* between physically identical starts, in normalized pose
    # and velocity coordinates. Zero real response is an explicit supervision.
    from ..rotations import log

    def vector(x):
        return torch.cat(
            (
                x[:, st.WP] / 0.02,
                log(x[:, st.WQ]) / 0.1,
                x[:, st.Q] / 0.1,
                x[:, st.OP] / 0.02,
                log(x[:, st.OQ]) / 0.1,
                x[:, st.OV] / 0.5,
                x[:, st.OW] / 2,
            ),
            -1,
        )

    pred = vector(state).reshape(len(BRANCHES), -1, 30)
    truth = vector(batch["next_state"][-1]).reshape_as(pred)
    return F.smooth_l1_loss(pred - pred[:1], truth - truth[:1])
