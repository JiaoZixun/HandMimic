"""Same-snapshot simulator interventions for causal WM supervision and validation."""

import torch
from torch.nn import functional as F
from .models import state as st
from .rewards import failure


CONTROL_NAMES = ("hold", "close", "open", "lift", "translate", "rotate") + tuple(
    f"finger_{finger}_{direction}" for finger in range(6) for direction in ("plus", "minus")
)


def controls(state):
    upper = state.new_tensor([1.308, 0.5997, 1.47, 1.47, 1.47, 1.47])
    hold = torch.cat((state.new_zeros(len(state), 6), 2 * state[:, st.TJ] / upper - 1), -1)
    out = {"hold": hold}
    for name in ("close", "open", "lift", "translate", "rotate"):
        a = hold.clone()
        if name == "close":
            a[:, 6:] = (a[:, 6:] + 0.25).clamp(-1, 1)
        if name == "open":
            a[:, 6:] = (a[:, 6:] - 0.25).clamp(-1, 1)
        if name == "lift":
            a[:, 2] = 0.25
        if name == "translate":
            a[:, 0] = 0.20
        if name == "rotate":
            a[:, 5] = 0.15
        out[name] = a
    for finger in range(6):
        for direction, sign in (("plus", 1), ("minus", -1)):
            a = hold.clone()
            a[:, 6 + finger] = (a[:, 6 + finger] + sign * 0.25).clamp(-1, 1)
            out[f"finger_{finger}_{direction}"] = a
    return out


@torch.no_grad()
def collect_interventions(env, snapshot, geometry, context, steps=4):
    """Execute every action branch in parallel from identical physical snapshots."""
    n, groups = len(geometry), len(CONTROL_NAMES)
    expanded = {k: v.repeat(groups, *([1] * (v.ndim - 1))) for k, v in snapshot.items()}
    env.restore(expanded)
    start = env.state()
    action = torch.cat(list(controls(start[:n]).values()))
    states, infos, failures = [start.clone()], [], []
    for _ in range(steps):
        nxt, info = env.step(action)
        # Keep finite failed trajectories and their failure labels.
        failed = failure(nxt, clearance=info["clearance"]) | ~info["valid"]
        states.append(torch.nan_to_num(nxt).clone())
        infos.append(info)
        failures.append(failed)
    states, failures = torch.stack(states), torch.stack(failures)
    branches = {}
    for index, name in enumerate(CONTROL_NAMES):
        rows = slice(index * n, (index + 1) * n)
        branches[name] = dict(
            states=states[:, rows],
            actions=action[rows][None].expand(steps, -1, -1).clone(),
            failures=failures[:, rows],
            info={key: torch.stack([item[key][rows].clone() for item in infos])
                  for key in ("normal_load", "contacts", "impulse", "angular_impulse",
                              "opposed", "slip", "targets", "clearance")},
        )
    return dict(branches=branches, geometry=geometry, context=context)


def response_vector(state, info, context, dt):
    weight = context[:, 0:1] * 9.81
    return torch.cat(
        (
            state[:, st.OV],
            state[:, st.OW] * 0.05,
            info["normal_load"][:, :6] / weight,
            info["normal_load"][:, 6:7] / weight,
            info["impulse"][:, :6].sum(-2) / (weight * dt),
            info["impulse"][:, 6] / (weight * dt),
            info["angular_impulse"][:, :6].sum(-2) / (weight * dt * 0.05),
            info["angular_impulse"][:, 6] / (weight * dt * 0.05),
            info["clearance"][:, None] / 0.03,
        ),
        -1,
    )


def paired_response_loss(world, batch):
    # One batched autoregressive pass supplies both ordinary and difference supervision.
    names = list(batch["branches"])
    branches = list(batch["branches"].values())
    groups, n = len(branches), len(batch["geometry"])
    states = torch.cat([b["states"] for b in branches], 1)
    actions = torch.cat([b["actions"] for b in branches], 1)
    info = {k: torch.cat([b["info"][k] for b in branches], 1) for k in branches[0]["info"]}
    context = batch["context"].repeat(groups, 1)
    geometry = batch["geometry"].repeat(groups, 1)
    ordinary, _, (state, predicted) = world.window_loss(
        states, actions, context, geometry,
        torch.cat([b["failures"] for b in branches], 1), info["contacts"],
        loads=info["normal_load"], impulses=info["impulse"],
        angular_impulses=info["angular_impulse"], opposed=info["opposed"],
        targets=info["targets"], slips=info["slip"], return_final=True,
    )
    pred = response_vector(state, predicted, context, world.dt).reshape(groups, n, -1)
    truth = response_vector(states[-1], {k: v[-1] for k, v in info.items()}, context, world.dt).reshape(groups, n, -1)
    hold = names.index("hold")
    return F.smooth_l1_loss(pred - pred[hold:hold+1], truth - truth[hold:hold+1]) + 0.25 * ordinary


@torch.no_grad()
def response_report(world, batch):
    names = list(batch["branches"])
    branches = list(batch["branches"].values())
    groups, n = len(branches), len(batch["geometry"])
    state = torch.cat([b["states"][0] for b in branches])
    actions = torch.cat([b["actions"] for b in branches], 1)
    context, geometry = batch["context"].repeat(groups, 1), batch["geometry"].repeat(groups, 1)
    targets = torch.cat([b["info"]["targets"] for b in branches], 1)
    for i, action in enumerate(actions):
        state, info = world.step(state, action, context, geometry, True, targets=targets[i])
    prediction = response_vector(state, info, context, world.dt).reshape(groups, n, -1)
    truth = response_vector(torch.cat([b["states"][-1] for b in branches]),
                            {k: torch.cat([b["info"][k][-1] for b in branches]) for k in branches[0]["info"]},
                            context, world.dt).reshape(groups, n, -1)
    pred = dict(zip(names, prediction.unbind(0)))
    actual = dict(zip(names, truth.unbind(0)))
    report = {}
    for name in pred:
        if name == "hold":
            continue
        p = pred[name] - pred["hold"]
        t = actual[name] - actual["hold"]
        informative = t.norm(dim=-1) > 1e-3
        cosine = F.cosine_similarity(p, t, dim=-1, eps=1e-7)
        report[name] = dict(
            count=len(t),
            informative_count=int(informative.sum()),
            zero_response_count=int((~informative).sum()),
            zero_response_rmse=float(p[~informative].square().mean().sqrt())
            if (~informative).any()
            else None,
            direction_accuracy=float((cosine[informative] > 0).float().mean())
            if informative.any()
            else None,
            cosine=float(cosine[informative].mean()) if informative.any() else None,
            response_rmse=float((p - t).square().mean().sqrt()),
        )
    return report
