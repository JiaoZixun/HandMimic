"""Held-out horizon/phase accuracy, action response, and BPTT finite differences."""

import torch
from .models import state as st
from .rotations import log, conj, mul, exp, normalize


@torch.no_grad()
def dynamics_report(wm, batch, horizons=(1, 4, 8, 32)):
    states, actions = batch["states"], batch["actions"]
    context, geometry = batch["context"], batch["geometry"]
    prediction = states[0]
    constant = states[0].clone()
    contact = batch["contacts"][..., :6].amax(-1) > 0.1
    reports = {}
    m = batch["tasks"][0]
    for step, action in enumerate(actions, 1):
        prediction = wm.step(
            prediction, action, context, geometry, targets=batch["targets"][step - 1]
        )
        constant = constant.clone()
        constant[:, st.OP] += wm.dt * constant[:, st.OV]
        constant[:, st.OQ] = normalize(mul(constant[:, st.OQ], exp(wm.dt * constant[:, st.OW])))
        if step not in horizons:
            continue
        true = states[step]
        groups = dict(
            all=torch.ones(len(action), device=action.device, dtype=torch.bool),
            approach=(m[:, 0] < 0.35) & ~contact[:step].any(0),
            contact=contact[:step].any(0) & (m[:, 1] < 0.35),
            bearing=m[:, 1] >= 0.35,
            slip=(batch["slip"][:step, :, :6].amax((0, 2)) > 0.05) & contact[:step].any(0),
            no_contact=~contact[:step].any(0),
        )
        result = {}
        for name, mask in groups.items():
            if not mask.any():
                result[name] = dict(count=0, trust=0.0)
                continue

            def rmse(x):
                return float(x[mask].square().mean().sqrt())

            e = (prediction[:, st.OP] - true[:, st.OP]).norm(dim=-1)
            cv = (constant[:, st.OP] - true[:, st.OP]).norm(dim=-1)
            frozen = (states[0, :, st.OP] - true[:, st.OP]).norm(dim=-1)
            normalized = st.error(prediction, true).square().mean(-1)[mask].mean()
            beats = rmse(e) < min(rmse(cv), rmse(frozen))
            # Static examples can verify absolute accuracy, but cannot alone
            # validate a causal contact response. Expose that distinction.
            static = float((true[mask, st.OP] - states[0, mask, st.OP]).norm(dim=-1).mean()) < 0.001
            trust = torch.exp(-normalized).item() if (beats or (static and name in ("all", "approach", "no_contact"))) else 0.0
            result[name] = dict(
                count=int(mask.sum()),
                object_position_rmse_m=rmse(e),
                object_rotation_rmse_rad=rmse(
                    log(mul(conj(true[:, st.OQ]), prediction[:, st.OQ])).norm(dim=-1)
                ),
                object_velocity_rmse_mps=rmse((prediction[:, st.OV] - true[:, st.OV]).norm(dim=-1)),
                wrist_position_rmse_m=rmse((prediction[:, st.WP] - true[:, st.WP]).norm(dim=-1)),
                constant_velocity_rmse_m=rmse(cv),
                frozen_object_rmse_m=rmse(frozen),
                normalized_error=float(normalized),
                beats_constant_velocity=rmse(e) < rmse(cv),
                beats_frozen_object=rmse(e) < rmse(frozen),
                trust=trust,
            )
        reports[str(step)] = result
    return dict(
        horizons=reports,
        windows=len(actions[0]),
        contact_transition_fraction=float(contact.float().mean()),
        interpretation="Phase/horizon prediction accuracy is distinct from paired physical action response.",
    )


@torch.no_grad()
def paired_response(wm, env, snapshot, geometry, context, steps=4):
    """Exact same real snapshot, paired hold/close/open/lift controls. No policy search."""
    env.restore(snapshot)
    start = env.state()

    hi = start.new_tensor([1.308, 0.5997, 1.47, 1.47, 1.47, 1.47])
    hold = torch.cat((start.new_zeros(len(start), 6), 2 * start[:, st.TJ] / hi - 1), -1)
    branches = {"hold": hold}
    for name in ("close", "open", "lift"):
        a = hold.clone()
        if name == "close":
            a[:, 6:] = (a[:, 6:] + 0.25).clamp(-1, 1)
        if name == "open":
            a[:, 6:] = (a[:, 6:] - 0.25).clamp(-1, 1)
        if name == "lift":
            a[:, 2] = 0.25
        branches[name] = a
    truth = {}
    prediction = {}
    loads = {}
    pred_loads = {}
    for name, a in branches.items():
        env.restore(snapshot)
        s = start.clone()
        for _ in range(steps):
            actual, info = env.step(a)
            s, pinfo = wm.step(s, a, context, geometry, True)
        truth[name] = actual
        prediction[name] = s
        loads[name] = info["normal_load"]
        pred_loads[name] = pinfo["normal_load"]
    response = {}
    qualities = []
    for name in ("close", "open", "lift"):
        real = truth[name][:, st.OV] - truth["hold"][:, st.OV]
        pred = prediction[name][:, st.OV] - prediction["hold"][:, st.OV]
        cosine = torch.nn.functional.cosine_similarity(real, pred, dim=-1, eps=1e-6)
        real_load = loads[name][:, :6].sum(-1) - loads["hold"][:, :6].sum(-1)
        pred_load = pred_loads[name][:, :6].sum(-1) - pred_loads["hold"][:, :6].sum(-1)
        informative = real.norm(dim=-1) > 0.001
        direction = float(cosine[informative].mean()) if informative.any() else None
        load_direction = ((real_load * pred_load) > 0) & (real_load.abs() > 0.01)
        if informative.any():
            qualities.append(max(0.0, direction))
        valid_load = real_load.abs() > 0.01
        if valid_load.any():
            magnitude = (
                1 - (real_load - pred_load).abs() / (real_load.abs() + pred_load.abs() + 1e-4)
            ).clamp(0, 1)
            qualities.append(float((load_direction.float() * magnitude)[valid_load].mean()))
        response[name] = dict(
            real_velocity_response_mps=real.tolist(),
            predicted_velocity_response_mps=pred.tolist(),
            real_load_response_N=real_load.tolist(),
            predicted_load_response_N=pred_load.tolist(),
            informative_velocity_count=int(informative.sum()),
            velocity_direction_cosine=direction,
            load_direction_agreement=float(load_direction.float().mean()),
            velocity_response_rmse=float((real - pred).square().mean().sqrt()),
        )
    env.restore(snapshot)
    return dict(
        branches=response,
        steps=steps,
        action_response_trust=sum(qualities) / len(qualities) if qualities else 0.0,
        informative_branches=len(qualities),
    )


def gradient_check(function, action, epsilon=1e-3):
    """Compare one scalar task rollout against central differences, all action DOFs."""
    a = action.detach().clone().requires_grad_()
    value = function(a)
    grad = torch.autograd.grad(value, a, allow_unused=True)[0] if value.requires_grad else None
    grad = torch.zeros_like(a) if grad is None else grad
    numeric = torch.zeros_like(a)
    for i in range(a.numel()):
        plus = a.detach().clone()
        minus = plus.clone()
        plus.reshape(-1)[i] += epsilon
        minus.reshape(-1)[i] -= epsilon
        with torch.no_grad():
            numeric.reshape(-1)[i] = (function(plus) - function(minus)) / (2 * epsilon)
    relative = (grad - numeric).norm() / (grad.norm() + numeric.norm() + 1e-6)
    return dict(
        autodiff_norm=float(grad.norm()),
        finite_difference_norm=float(numeric.norm()),
        relative_error=float(relative),
        finite=bool(grad.isfinite().all()),
        autodiff=grad.detach().tolist(),
        finite_difference=numeric.tolist(),
    )


@torch.no_grad()
def evaluate_dynamics(cfg, checkpoint, split="test", worlds=32, steps=128, initial_checkpoint=None):
    from .data.library import MotionLibrary, future_goals
    from .models import WorldModel, Actor
    from .trainer import Runner, policy_action
    from .rewards import failure, Rewards
    from .replay import BatchedReplay
    from .schema import check_checkpoint
    from .envs.physics import HandObjectEnv

    torch.manual_seed(cfg.seed + 91)
    lib = MotionLibrary(cfg.paths.cache, split, cfg.object_id, cfg.device, cfg.correct_approach)
    d = torch.load(checkpoint, map_location=cfg.device, weights_only=False)
    check_checkpoint(d)
    wm = WorldModel(cfg.hidden, cfg.dt, cfg.model_variant, cfg.substeps).to(cfg.device).eval()
    wm.load_state_dict(d["wm"])
    actor = Actor(cfg.hidden, cfg.history, cfg.future_frames).to(cfg.device).eval()
    actor.load_state_dict(d["actor"])
    initial = None
    if initial_checkpoint:
        z = torch.load(initial_checkpoint, map_location=cfg.device, weights_only=False)
        check_checkpoint(z)
        initial = (
            WorldModel(cfg.hidden, cfg.dt, cfg.model_variant, cfg.substeps).to(cfg.device).eval()
        )
        initial.load_state_dict(z["wm"])
    runner = Runner(cfg, lib, sorted(lib.object_ids)[0], worlds)
    replay = BatchedReplay(worlds, steps + 1, cfg.device)
    ids = torch.arange(worlds, device=cfg.device)
    replay.bind(ids, runner.context, runner.geometry)
    snapshots = {}
    reward = Rewards()
    try:
        for _ in range(steps):
            s = runner.env.state()
            m = runner.task.clone()
            goal = future_goals(lib, s, runner.ids, m, cfg.future_frames)
            ref = lib.reference(runner.ids, m, 1)
            a = policy_action(actor, s, runner.history, goal, runner.geometry, ref, task=m)
            nxt, info = runner.env.step(a)
            info["dt"] = cfg.dt
            runner.advance(nxt, info)
            failed = failure(nxt, clearance=info["clearance"]) | ~info["valid"]
            done = failed | runner.timeout()
            rr, _ = reward(nxt, a, ref, runner.task, runner.geometry, info, s[:, st.PA],
                           before=s, previous_info=runner.last_info)
            for key in ("normal_load", "impulse", "slip", "clearance"):
                runner.last_info[key] = info[key].clone()
            replay.add_batch(
                ids,
                s,
                nxt,
                a,
                failed,
                done,
                info["valid"],
                info,
                runner.ids,
                runner.frames - 1,
                m,
                runner.task,
                rr,
            )
            replay.advance()
            for name, mask in dict(
                approach=info["contacts"][:, :6].amax(-1) < 0.1,
                contact=info["contacts"][:, :6].amax(-1) > 0.1,
                bearing=runner.task[:, 1] > 0.35,
            ).items():
                if name not in snapshots and mask.any():
                    j = mask.nonzero().flatten()[:1]
                    snapshots[name] = runner.env.snapshot(j)
            runner.reset(done.nonzero().flatten())
        reports = {}
        boundary_gradients = {}
        for h in (1, 4, 8, 32):
            try:
                b = replay.sample(256, h, cfg.device, validation=True)
                reports[str(h)] = dynamics_report(wm, b, (h,))
                if h == 8:
                    for name, column, level in (
                        ("approach_to_grasp", 0, 0.5),
                        ("grasp_to_carry", 1, 0.35),
                    ):
                        start = b["tasks"][0, :, column] - level
                        end = b["tasks"][-1, :, column] - level
                        crossings = ((start < 0) & (end >= 0)).nonzero().flatten()
                        if not len(crossings):
                            boundary_gradients[name] = dict(
                                available=False, reason="no real boundary-crossing window"
                            )
                            continue
                        j = int(crossings[0])
                        idx = slice(j, j + 1)

                        def objective(first_action):
                            state = b["states"][0, idx].detach()
                            memory = b["tasks"][0, idx].detach()
                            values = state.new_zeros(())
                            previous_info = None
                            for t in range(h):
                                a = first_action if t == 0 else b["actions"][t, idx].detach()
                                before = state
                                state, signal = wm.step(
                                    state, a, b["context"][idx], b["geometry"][idx], True
                                )
                                from .interaction import update_task

                                memory = update_task(
                                    state,
                                    memory,
                                    signal,
                                    b["geometry"][idx],
                                    lib.grasp_frames[b["clip"][idx]],
                                    lib.lengths[b["clip"][idx]] - 1,
                                    cfg.dt,
                                    wm.interaction,
                                )
                                ref = lib.reference(b["clip"][idx], memory)
                                _, term = reward(state, a, ref, memory, b["geometry"][idx], signal,
                                                 before=before, previous_info=previous_info)
                                previous_info = signal
                                values = values + term["loss_C" if column == 1 else "loss_G"].sum()
                            return values

                        with torch.enable_grad():
                            boundary_gradients[name] = dict(
                                available=True, **gradient_check(objective, b["actions"][0, idx])
                            )
                if initial is not None:
                    reports[str(h)]["initial_on_same_transitions"] = dynamics_report(
                        initial, b, (h,)
                    )
            except ValueError as e:
                reports[str(h)] = {"error": str(e)}
        env = HandObjectEnv(
            PathScene(cfg, runner.oid), device=cfg.device, dt=cfg.dt, substeps=cfg.substeps
        )
        try:
            responses = {
                name: paired_response(wm, env, snap, runner.geometry[:1], runner.context[:1])
                for name, snap in snapshots.items()
            }
        finally:
            env.close()
        return dict(
            split=split,
            source="fresh simulator transitions; no fitting",
            horizons=reports,
            paired_physical_responses=responses,
            boundary_gradients=boundary_gradients,
            missing_phases=[x for x in ("approach", "contact", "bearing") if x not in snapshots],
        )
    finally:
        runner.env.close()


def PathScene(cfg, oid):
    from pathlib import Path

    return Path(cfg.paths.cache) / "objects" / str(oid) / "scene.xml"
