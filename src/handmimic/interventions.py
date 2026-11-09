"""Same-snapshot simulator interventions for causal WM supervision and validation."""

import torch
from torch.nn import functional as F
from .models import state as st
from .rewards import failure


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
    return out


@torch.no_grad()
def collect_interventions(env, snapshot, geometry, context, steps=4):
    env.restore(snapshot)
    start = env.state()
    branches = {}
    for name, action in controls(start).items():
        env.restore(snapshot)
        states = [start.clone()]
        infos = []
        failures = []
        for _ in range(steps):
            nxt, info = env.step(action)
            if not info["valid"].all():
                raise ValueError("invalid simulator intervention")
            states.append(nxt.clone())
            infos.append(info)
            failures.append(failure(nxt, clearance=info["clearance"]))
        branches[name] = dict(
            states=torch.stack(states),
            actions=action[None].expand(steps, -1, -1).clone(),
            failures=torch.stack(failures),
            info={
                key: torch.stack([item[key] for item in infos])
                for key in (
                    "normal_load",
                    "contacts",
                    "impulse",
                    "angular_impulse",
                    "opposed",
                    "slip",
                    "targets",
                    "clearance",
                )
            },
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
    prediction = {}
    truth = {}
    ordinary = []
    for name, branch in batch["branches"].items():
        state = branch["states"][0]
        for i, action in enumerate(branch["actions"]):
            state, info = world.step(
                state,
                action,
                batch["context"],
                batch["geometry"],
                True,
                targets=branch["info"]["targets"][i],
            )
        prediction[name] = response_vector(state, info, batch["context"], world.dt)
        truth[name] = response_vector(
            branch["states"][-1],
            {k: v[-1] for k, v in branch["info"].items()},
            batch["context"],
            world.dt,
        )
        # Each real branch also supplies an ordinary autoregressive transition target.
        loss, _ = world.window_loss(
            branch["states"],
            branch["actions"],
            batch["context"],
            batch["geometry"],
            branch["failures"],
            branch["info"]["contacts"],
            loads=branch["info"]["normal_load"],
            impulses=branch["info"]["impulse"],
            angular_impulses=branch["info"]["angular_impulse"],
            opposed=branch["info"]["opposed"],
            targets=branch["info"]["targets"],
            slips=branch["info"]["slip"],
        )
        ordinary.append(loss)
    diffs = []
    for name in prediction:
        if name == "hold":
            continue
        diffs.append(
            F.smooth_l1_loss(prediction[name] - prediction["hold"], truth[name] - truth["hold"])
        )
    return torch.stack(diffs).mean() + 0.25 * torch.stack(ordinary).mean()


@torch.no_grad()
def response_report(world, batch):
    pred = {}
    actual = {}
    report = {}
    for name, branch in batch["branches"].items():
        state = branch["states"][0]
        for i, a in enumerate(branch["actions"]):
            state, info = world.step(
                state,
                a,
                batch["context"],
                batch["geometry"],
                True,
                targets=branch["info"]["targets"][i],
            )
        pred[name] = response_vector(state, info, batch["context"], world.dt)
        actual[name] = response_vector(
            branch["states"][-1],
            {k: v[-1] for k, v in branch["info"].items()},
            batch["context"],
            world.dt,
        )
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
