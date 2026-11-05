"""Check held-out physical dynamics against zero-motion and constant-velocity models."""

import torch
from .models import state as st
from .rotations import log, conj, mul


@torch.no_grad()
def dynamics_report(wm, batch, horizons=(1, 4, 8, 32)):
    states, actions = batch["states"], batch["actions"]
    context, geometry = batch["context"], batch["geometry"]
    contact = batch["contacts"].max(-1).values > 0
    prediction = states[0]
    constant = states[0]
    reports = {}
    for step, action in enumerate(actions, 1):
        prediction = wm.step(prediction, action, context, geometry)
        constant = st.integrate(
            constant, torch.zeros(len(action), st.DELTA_DIM, device=action.device), action, wm.dt
        )
        if step not in horizons:
            continue
        true = states[step]
        groups = {
            "all": torch.ones(len(action), device=action.device, dtype=torch.bool),
            "contact": contact[:step].any(0),
            "no_contact": ~contact[:step].any(0),
        }
        result = {}
        for name, mask in groups.items():
            count = int(mask.sum())
            if not count:
                result[name] = dict(count=0)
                continue
            e = (prediction[:, st.OP] - true[:, st.OP]).norm(dim=-1)
            baseline = (constant[:, st.OP] - true[:, st.OP]).norm(dim=-1)
            still = (states[0, :, st.OP] - true[:, st.OP]).norm(dim=-1)

            def rmse(x):
                return float(x[mask].square().mean().sqrt())

            result[name] = dict(
                count=count,
                object_position_rmse_m=rmse(e),
                constant_velocity_rmse_m=rmse(baseline),
                frozen_object_rmse_m=rmse(still),
                object_rotation_rmse_rad=rmse(
                    log(mul(conj(true[:, st.OQ]), prediction[:, st.OQ])).norm(dim=-1)
                ),
                object_velocity_rmse_mps=rmse((prediction[:, st.OV] - true[:, st.OV]).norm(dim=-1)),
                wrist_position_rmse_m=rmse((prediction[:, st.WP] - true[:, st.WP]).norm(dim=-1)),
                beats_constant_velocity=rmse(e) < rmse(baseline),
                beats_frozen_object=rmse(e) < rmse(still),
            )
        reports[str(step)] = result
    probability = wm.contact_logits(
        states[1:], geometry[None].expand(len(actions), -1, -1)
    ).sigmoid()
    labels = batch["contacts"] > 0
    selected = probability > 0.5
    tp = (selected & labels).sum().float()
    precision = float(tp / selected.sum().clamp_min(1))
    recall = float(tp / labels.sum().clamp_min(1))
    # The same real initial states and changed actions test action sensitivity. This
    # is a diagnostic of dependence; it is not a physical counterfactual accuracy test.
    perm = torch.roll(actions[0], 1, 0)
    original = wm.step(states[0], actions[0], context, geometry)
    changed = wm.step(states[0], perm, context, geometry)
    return dict(
        horizons=reports,
        windows=len(actions[0]),
        contact_transition_fraction=float(contact.float().mean()),
        contact_precision=precision,
        contact_recall=recall,
        action_swap_object_delta_m=float(
            (original[:, st.OP] - changed[:, st.OP]).norm(dim=-1).mean()
        ),
        interpretation="Contact dynamics require errors below both baselines on contact windows. "
        "Action sensitivity alone does not establish physical correctness.",
    )


@torch.no_grad()
def evaluate_dynamics(cfg, checkpoint, split="test", worlds=32, steps=128, initial_checkpoint=None):
    from .data.library import MotionLibrary, future_goals
    from .models import WorldModel, Actor
    from .trainer import Runner, policy_action
    from .rewards import failure
    from .replay import BatchedReplay

    torch.manual_seed(cfg.seed + 91)
    lib = MotionLibrary(cfg.paths.cache, split, cfg.object_id, cfg.device)
    d = torch.load(checkpoint, map_location=cfg.device, weights_only=False)
    wm = WorldModel(cfg.hidden, cfg.dt).to(cfg.device).eval()
    actor = Actor(cfg.hidden, cfg.history, cfg.future_frames).to(cfg.device).eval()
    wm.load_state_dict(d["wm"])
    initial_wm = None
    if initial_checkpoint:
        initial_wm = WorldModel(cfg.hidden, cfg.dt).to(cfg.device).eval()
        initial_wm.load_state_dict(
            torch.load(initial_checkpoint, map_location=cfg.device, weights_only=False)["wm"]
        )
    actor.load_state_dict(d["actor"])
    runner = Runner(cfg, lib, sorted(lib.object_ids)[0], worlds)
    replay = BatchedReplay(worlds, steps + 1, cfg.device)
    ids = torch.arange(worlds, device=cfg.device)
    replay.bind(ids, runner.context, runner.geometry)
    try:
        for _ in range(steps):
            s = runner.env.state()
            goals = future_goals(lib, s, runner.ids, runner.frames + 1, cfg.future_frames)
            ref = lib.at(runner.ids, runner.frames + 1)
            a = policy_action(
                actor, s, runner.history, goals, runner.geometry, ref, cfg.residual_scale
            )
            nxt, info = runner.env.step(a)
            failed = failure(nxt, ref) | ~info["valid"]
            done = failed | (runner.frames + 1 >= lib.lengths[runner.ids] - 1)
            replay.add_batch(
                ids,
                s,
                nxt,
                a,
                failed,
                done,
                info["valid"],
                info["contacts"],
                runner.ids,
                runner.frames,
            )
            replay.advance()
            runner.frames += 1
            runner.history = torch.cat((runner.history[:, 1:], st.features(nxt)[:, None]), 1)
            runner.reset(done.nonzero().flatten())
        reports = {}
        # Each horizon has its own uniformly sampled legal starts, including terminal transitions.
        for h in (1, 4, 8, 32):
            try:
                b = replay.sample(512, h, cfg.device, validation=True)
                reports[str(h)] = dynamics_report(wm, b, horizons=(h,))
                if initial_wm is not None:
                    reports[str(h)]["untrained_on_identical_transitions"] = dynamics_report(
                        initial_wm, b, horizons=(h,)
                    )
            except ValueError as error:
                reports[str(h)] = dict(error=str(error))
        return dict(split=split, source="fresh simulator transitions; no fitting", metrics=reports)
    finally:
        runner.env.close()
