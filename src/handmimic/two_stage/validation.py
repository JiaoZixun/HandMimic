"""Fresh held-out, same-snapshot causal tests; no trust from equivalent actions."""

import torch

from ..models import state as st
from ..models.endpoint_policy import DRIVE_UPPER, limit_targets, targets_to_action
from ..rotations import exp, mul
from .env import TwoStageEnv
from .library import ContactLibrary
from .runner import TwoStageRunner
from .task import update_task, transition_reward, release_strength
from .world import REGIMES


def extrapolate(state, dt):
    out = state.clone()
    for p, v, q, w in ((st.WP, st.WV, st.WQ, st.WW), (st.OP, st.OV, st.OQ, st.OW)):
        out[:, p] = state[:, p] + dt * state[:, v]
        out[:, q] = mul(state[:, q], exp(dt * state[:, w]))
    out[:, st.Q] = state[:, st.Q] + dt * state[:, st.QD]
    return out


def informative_ranking(actual, predicted, epsilon=1e-3):
    """Each branch differs from hold; equal physical returns supply no evidence."""
    delta = actual[1:] - actual[:1]
    prediction = predicted[1:] - predicted[:1]
    valid = delta.abs() > epsilon
    return dict(
        informative_count=int(valid.sum()),
        equivalent_count=int((~valid).sum()),
        accuracy=float(((delta * prediction > 0) & valid).sum() / valid.sum())
        if valid.any()
        else None,
    )


def gate_report(errors, ranking, cfg):
    tested = all(str(h) in errors for h in (1, 4, 8))
    better = tested and all(
        v["wm"] < cfg.max_wm_baseline_ratio * min(v["stationary"], v["constant_velocity"])
        for v in errors.values()
    )
    informative = ranking["informative_count"] >= cfg.min_informative_pairs
    accepted = (
        better
        and informative
        and ranking["accuracy"] is not None
        and ranking["accuracy"] >= cfg.min_action_accuracy
    )
    return dict(
        accepted=bool(accepted), prediction_pass=bool(better), ranking=ranking, errors=errors
    )


@torch.no_grad()
def validate(cfg, policy, world, surface, stage_a=None):
    lib = ContactLibrary(cfg, "val")
    n = min(cfg.validation_pairs, len(lib.names) * cfg.eval_trials)
    runner = TwoStageRunner(
        cfg, lib, policy, surface, n, evaluation=True, full_episode=True, stage_a=stage_a
    )
    snapshots = []
    try:
        runner.reset(
            torch.arange(n, device=cfg.device), torch.arange(n, device=cfg.device) % len(lib.names)
        )
        # Fresh remote-start rollout supplies all actually visited regimes. Snapshot
        # dwell times are bounded instead of declaring unvisited contact as trusted.
        per_regime = {k: 0 for k in range(len(REGIMES))}
        for t in range(int(cfg.episode_seconds / cfg.dt)):
            snap = runner.env.snapshot()
            state = runner.env.state()
            task, history, ids = runner.task.clone(), runner.history.clone(), runner.ids.clone()
            entry, _ = runner.step()
            present = {int(g) for g in entry["regime"].unique()}
            needed = {g for g in present if per_regime[g] < 8}
            if needed and (t % max(1, int(0.25 / cfg.dt)) == 0 or any(g > 0 for g in needed)):
                for g in needed:
                    per_regime[g] += 1
                snapshots.append(
                    dict(
                        snapshot=snap,
                        state=state,
                        task=task,
                        history=history,
                        ids=ids,
                        regime=entry["regime"],
                    )
                )
            # Continue the full source episode even after the approach quota,
            # otherwise contact/bearing regimes could never be inspected.
    finally:
        runner.close()
    errors = {g: {str(h): [] for h in (1, 4, 8)} for g in REGIMES}
    actual_returns = {g: [] for g in REGIMES}
    predicted_returns = {g: [] for g in REGIMES}
    env = TwoStageEnv(lib.object_dir / "scene.xml", cfg, n * 5)
    try:
        # Branches: wait, inward shift, lateral shift, open, close-and-lift.
        for sample in snapshots:
            state = sample["state"].repeat(5, 1)
            task = sample["task"].repeat(5, 1)
            ids = sample["ids"].repeat(5)
            history = sample["history"].repeat(5, 1, 1)
            snap = {k: v.repeat(5, *([1] * (v.ndim - 1))) for k, v in sample["snapshot"].items()}
            env.restore(snap)
            env.region_reader.patches.copy_(lib.patches[ids])
            pred = state.clone()
            pred_task = task.clone()
            initial = state.clone()
            actual = state.new_zeros(5 * n)
            imagined = actual.clone()
            alive_actual = torch.ones_like(actual)
            alive_imagined = torch.ones_like(actual)
            for t in range(8):
                action = state.new_zeros(5 * n, 21)
                action[n : 2 * n, :15] = -0.15
                action[2 * n : 3 * n, 15] = 0.15
                action[4 * n :, 17] = 0.15
                memory, targets, _ = policy.execute(
                    state, task, action, lib.patches[ids], lib.confidence[ids], lib.seed[ids]
                )
                targets[:n] = state[:n, 50:63]
                targets[3 * n : 4 * n, 7:] = (state[3 * n : 4 * n, st.TJ] - 0.015).clamp_min(0)
                targets[4 * n :, 7:] = torch.minimum(
                    state[4 * n :, st.TJ] + 0.015, state.new_tensor(DRIVE_UPPER)
                )
                targets = limit_targets(state, targets, state.new_ones(len(state)))
                memory = targets_to_action(state, targets)
                env.set_mode(env.fixed, strength=release_strength(task, cfg, True))
                nxt, info = env.step_targets(targets, memory)
                nt, events = update_task(state, nxt, task, info, lib, ids, cfg)
                value, _ = transition_reward(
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
                actual += cfg.gamma**t * alive_actual * value
                alive_actual *= ~(events["terminated"] | events["handover"])
                pn, pi = world.step(
                    pred,
                    memory,
                    targets,
                    env.context,
                    lib.geometry.expand(5 * n, -1),
                    pred_task,
                    lib.patches[ids],
                    lib.confidence[ids],
                    zero_assistance=True,
                )
                pt, pe = update_task(pred, pn, pred_task, pi, lib, ids, cfg)
                pv, _ = transition_reward(
                    surface,
                    pred,
                    pn,
                    pred_task,
                    pt,
                    pi,
                    pe,
                    lib.patches[ids],
                    lib.confidence[ids],
                    cfg,
                    True,
                )
                imagined += cfg.gamma**t * alive_imagined * pv
                alive_imagined *= ~(pe["terminated"] | pe["handover"])
                if t + 1 in (1, 4, 8):
                    wm = st.error(pn, nxt).square().mean(-1).reshape(5, n)
                    stationary = st.error(initial, nxt).square().mean(-1).reshape(5, n)
                    cv = (
                        st.error(extrapolate(initial, (t + 1) * cfg.dt), nxt)
                        .square()
                        .mean(-1)
                        .reshape(5, n)
                    )
                    for g, name in enumerate(REGIMES):
                        mask = sample["regime"] == g
                        if mask.any():
                            errors[name][str(t + 1)].append(
                                torch.stack(
                                    (
                                        wm[:, mask].mean(),
                                        stationary[:, mask].mean(),
                                        cv[:, mask].mean(),
                                    )
                                )
                            )
                state, task, pred, pred_task = nxt, nt, pn, pt
            for g, name in enumerate(REGIMES):
                mask = sample["regime"] == g
                if mask.any():
                    actual_returns[name].append(actual.reshape(5, n)[:, mask])
                    predicted_returns[name].append(imagined.reshape(5, n)[:, mask])
    finally:
        env.close()
    result = {}
    for name in REGIMES:
        e = {
            h: dict(zip(("wm", "stationary", "constant_velocity"), torch.stack(v).mean(0).tolist()))
            for h, v in errors[name].items()
            if v
        }
        rank = (
            informative_ranking(
                torch.cat(actual_returns[name], 1), torch.cat(predicted_returns[name], 1)
            )
            if actual_returns[name]
            else dict(informative_count=0, equivalent_count=0, accuracy=None)
        )
        result[name] = gate_report(e, rank, cfg)
    return dict(
        source_split="val",
        source_ids=lib.names,
        regimes=result,
        real_transitions=n * int(cfg.episode_seconds / cfg.dt) + len(snapshots) * n * 5 * 8,
    )
