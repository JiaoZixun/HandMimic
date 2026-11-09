"""Physical units, controller equivalence, reset provenance and cross-stage derivatives."""

import numpy as np
import pytest
import torch
from handmimic.envs.physics import HandObjectEnv
from handmimic.models import state as st, WorldModel
from handmimic.robot import InspireKinematics, TIP_LINKS, JOINT_NAMES
from handmimic.rotations import exp
from handmimic.interaction import (
    TASK_DIM,
    MODE,
    TAU,
    InteractionGeometry,
    initial_task,
    stage_weights,
    update_task,
)
from handmimic.replay import BatchedReplay, FIELDS
from handmimic.starts import SnapshotBank, bearing_certificate
from handmimic.diagnostics import gradient_check
from handmimic.rewards import Rewards, physical_grasp_terms
from handmimic.schema import check_checkpoint


def cube_geometry(n=1, device="cpu", dtype=torch.float32):
    import trimesh

    mesh = trimesh.creation.box((0.04, 0.04, 0.04))
    points, faces = trimesh.sample.sample_surface(mesh, 64, seed=5)
    normal = mesh.face_normals[faces]
    return torch.tensor(
        np.concatenate((points, normal), -1).reshape(1, -1), device=device, dtype=dtype
    ).expand(n, -1)


def tabletop(env, n=1):
    s = st.initial_state(n, env.device)
    s[:, st.OP] = torch.tensor([0.3, 0, 0.02], device=env.device)
    s[:, st.WP] = torch.tensor([0.0, 0.0, 0.45], device=env.device)
    env.reset(s)
    return env.state()


def test_fk_palm_calibration_and_control_memory(scene):
    env = HandObjectEnv(scene)
    s = tabletop(env)
    s[:, st.WQ] = exp(torch.tensor([[0.3, -0.5, 0.7]]))
    kin = InspireKinematics()
    expanded = kin.expand(torch.tensor([[0.4, 0.3, 0.5, 0.6, 0.7, 0.8]]))
    s[:, st.Q] = torch.stack([expanded[j] for j in JOINT_NAMES], -1)
    env.reset(s)
    tips = kin.fingertip_positions(s[:, st.WP], s[:, st.WQ], s[:, st.Q])[0]
    np.testing.assert_allclose(
        tips.numpy(),
        np.stack([env.datas[0].xpos[env.model.body(t).id] for t in TIP_LINKS]),
        atol=2e-7,
    )
    calibration = kin.enclosure_calibration()
    assert calibration["tips"].shape == (3, 5, 3)
    assert np.all(calibration["half_extent"] > 0)
    before = env.state()
    a = torch.randn(1, 12).tanh()
    true, info = env.step(a)
    torch.testing.assert_close(true[:, 50:63], st.targets_tensor(before, a))
    torch.testing.assert_close(info["targets"], true[:, 50:63])
    env.close()


@pytest.mark.parametrize("backend", ["native", "warp"])
def test_physics_replay_accepts_absolute_retarget_targets(scene, backend):
    if backend == "warp" and not torch.cuda.is_available():
        pytest.skip("CUDA needed for Warp absolute-target replay")
    device = "cuda:0" if backend == "warp" else "cpu"
    env = HandObjectEnv(scene, substeps=4, backend=backend, device=device)
    before = tabletop(env)
    target = torch.cat(
        (before[:, st.WP] + before.new_tensor([[0.01, 0, 0]]),
         before[:, st.WQ], before[:, st.Q][:, st.DRIVES.to(device)]),
        -1,
    )
    after, info = env.step(torch.zeros(1, 12, device=device), targets=target)
    torch.testing.assert_close(info["targets"], target)
    assert after[0, st.WP][0] > before[0, st.WP][0]
    env.close()


@pytest.mark.parametrize("height", [0.02, 0.6])
def test_world_com_impulse_balance_and_snapshot_replay(scene, height):
    env = HandObjectEnv(scene)
    s = tabletop(env)
    s[:, st.OP][..., 2] = height
    env.reset(s)
    a = torch.zeros(1, 12)
    a[:, 6:] = -1
    for _ in range(12):
        env.step(a)
    before = env.state()
    snapshot = env.snapshot()
    after, info = env.step(a)
    _, v0, _ = st.com_state(before, env.context)
    _, v1, _ = st.com_state(after, env.context)
    gravity = env.context[:, 15:18] * env.dt * env.context[:, :1]
    torch.testing.assert_close(
        (v1 - v0) * env.context[:, :1], gravity + info["impulse"].sum(1), atol=4e-5, rtol=2e-3
    )
    if height == 0.02:
        assert abs(float(info["impulse"][0, 6, 2]) - 0.15 * 9.81 * 0.02) < 0.001
    else:
        assert info["normal_load"].sum() == 0
    env.restore(snapshot)
    replayed, again = env.step(a)
    torch.testing.assert_close(after, replayed, atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(info["impulse"], again["impulse"], atol=1e-5, rtol=1e-3)
    env.close()


def test_com_offset_and_angular_momentum():
    s = st.initial_state(1).double()
    ctx = torch.zeros(1, 20, dtype=torch.float64)
    ctx[:, 0] = 0.3
    ctx[:, 1:10] = torch.diag(torch.tensor([0.001, 0.002, 0.003], dtype=torch.float64)).reshape(
        1, -1
    )
    ctx[:, 10:13] = torch.tensor([0.02, -0.01, 0.03])
    s[:, st.OW] = torch.tensor([0.2, 0.4, -0.1])
    cp, cv, omega = st.com_state(s, ctx)
    j = torch.tensor([[0.01, 0.02, 0.03]], dtype=torch.float64)
    k = j * 0.01
    op, oq, ov, ow = st.rigid_object(s, ctx, j, k, 0.02)
    nxt = s.clone()
    nxt[:, st.OP], nxt[:, st.OQ], nxt[:, st.OV], nxt[:, st.OW] = op, oq, ov, ow
    _, nv, _ = st.com_state(nxt, ctx)
    torch.testing.assert_close(nv, cv + j / 0.3, rtol=1e-9, atol=1e-9)


def test_far_field_has_no_object_action_path_and_coulomb_bound(scene):
    env = HandObjectEnv(scene)
    s = tabletop(env)
    wm = WorldModel(32)
    a = torch.zeros(1, 12, requires_grad=True)
    nxt, info = wm.step(s, a, env.context, cube_geometry(), True)
    grad = torch.autograd.grad(nxt[:, st.OP].sum(), a, retain_graph=True)[0]
    assert grad.abs().max() < 1e-10
    assert torch.equal(info["impulse"][:, :6], torch.zeros(1, 6, 3))
    assert (info["normal_load"] >= 0).all()
    grad = torch.autograd.grad(nxt[:, st.WP].sum(), a)[0]
    assert grad[:, :3].abs().min() > 1e-5
    env.close()


def test_task_stage_continuity_and_geometry_gradient(scene):
    env = HandObjectEnv(scene)
    s = tabletop(env)
    wm = WorldModel(32)
    geom = cube_geometry()
    geo = InteractionGeometry()
    m = initial_task(s, torch.tensor([4.0]))
    m[:, :2] = torch.tensor([0.49, 0.01])
    m[:, MODE] = 1
    assert torch.allclose(stage_weights(m).sum(-1), torch.ones(1))
    a = torch.zeros(1, 12, requires_grad=True)
    nxt, info = wm.step(s, a, env.context, geom, True)
    nm = update_task(nxt, m, info, geom, 4.0, 100.0, geo=geo)
    assert nm.requires_grad and torch.isfinite(nm).all()
    torch.testing.assert_close(nm[:, TAU], m[:, TAU])
    surface = geom.reshape(1, 64, 6)
    target = (geo.candidates(s)[:, :5] - s[:, None, st.OP]).detach()
    target = target + torch.tensor([0.025, 0.0, 0.0])
    ref = dict(states=s.clone(), approach_confidence=torch.ones(1),
               intent_anchor=target, intent_normal=surface[:, :5, 3:],
               intent_radius=torch.full((1, 5), 0.008),
               intent_confidence=torch.ones(1, 5))
    _, terms = Rewards()(
        nxt, a, ref, nm, geom, info, s[:, st.PA], anchor=(s[:, st.OP], s[:, st.OQ]),
        before=s,
    )
    g = torch.autograd.grad(terms["loss_G"].sum(), a)[0]
    assert g.isfinite().all() and g.abs().sum() > 0
    env.close()


def test_physical_reward_requires_thumb_and_finger_not_palm():
    info = dict(weight=torch.ones(1), normal_load=torch.zeros(1, 7),
                impulse=torch.zeros(1, 7, 3), slip=torch.zeros(1, 7),
                clearance=torch.tensor([0.03]), opposed=torch.ones(1), dt=0.02)
    info["normal_load"][0, 6] = 1
    assert physical_grasp_terms(info)["opposed"].item() == 0
    info["normal_load"][0, 0] = 0.8
    info["normal_load"][0, 5] = 0.8
    info["normal_load"][0, 6] = 0
    info["impulse"][0, 0, 2] = 0.01
    info["impulse"][0, 5, 2] = 0.01
    assert physical_grasp_terms(info)["opposed"].item() == 0
    assert not bearing_certificate(info).item()
    info["normal_load"][0, 1] = 0.8
    assert physical_grasp_terms(info)["opposed"].item() > 0
    assert bearing_certificate(info).item()


def test_stationary_intent_has_no_progress_and_penetration_cost():
    s = st.initial_state(1)
    geom = cube_geometry()
    surface = geom.reshape(1, 64, 6)
    ref = dict(states=s.clone(), approach_confidence=torch.ones(1),
               intent_anchor=surface[:, :5, :3], intent_normal=surface[:, :5, 3:],
               intent_radius=torch.full((1, 5), 0.012),
               intent_confidence=torch.ones(1, 5))
    task = initial_task(s, torch.tensor([1.0]))
    task[:, MODE] = 1
    info = dict(weight=torch.ones(1), normal_load=torch.zeros(1, 7),
                impulse=torch.zeros(1, 7, 3), slip=torch.zeros(1, 7),
                clearance=torch.zeros(1), penetration=torch.zeros(1),
                opposed=torch.zeros(1), dt=0.02)
    reward = Rewards()
    clean, terms = reward(s, torch.zeros(1, 12), ref, task, geom, info, before=s)
    assert terms["region_progress"].item() == 0
    assert terms["contact_gain"].item() == 0
    assert terms["stable_gain"].item() == 0
    info["penetration"] = torch.tensor([0.01])
    penetrating, _ = reward(s, torch.zeros(1, 12), ref, task, geom, info, before=s)
    assert penetrating.item() < clean.item()
    invalid = s.clone()
    invalid[:, 0] = float("nan")
    invalid_reward, _ = reward(invalid, torch.zeros(1, 12), ref, task, geom, info, before=s)
    assert invalid_reward.item() == -5


def test_task_clock_waits_for_six_bearing_steps_and_stops_on_drop():
    s = st.initial_state(1)
    geometry = cube_geometry()
    memory = initial_task(s, torch.tensor([3.0]))
    memory[:, MODE] = 1
    info = dict(weight=torch.ones(1), normal_load=torch.zeros(1, 7),
                impulse=torch.zeros(1, 7, 3), slip=torch.zeros(1, 7),
                clearance=torch.tensor([0.03]), opposed=torch.ones(1), dt=0.02)
    info["normal_load"][0, :2] = 0.8
    info["impulse"][0, :2, 2] = 0.01
    for step in range(6):
        memory = update_task(s, memory, info, geometry, 3.0, 100.0)
        assert memory[0, MODE] == (2 if step == 5 else 1)
        assert memory[0, TAU] == (4 if step == 5 else 3)
    info["normal_load"].zero_()
    memory = update_task(s, memory, info, geometry, 3.0, 100.0)
    assert memory[0, MODE] == 1 and memory[0, TAU] == 4


def test_bptt_autodiff_matches_central_difference_across_stages(scene):
    env = HandObjectEnv(scene)
    s = tabletop(env).double()
    wm = WorldModel(16).double()
    context = env.context.double()
    geom = cube_geometry(dtype=torch.float64)
    m = initial_task(s, torch.tensor([1.0], dtype=torch.float64))
    m[:, :2] = torch.tensor([0.5, 0.5])

    def objective(a):
        x = s
        memory = m
        for _ in range(4):
            x, info = wm.step(x, a, context, geom, True)
            memory = update_task(x, memory, info, geom, 1.0, 100.0, geo=wm.interaction)
        w = stage_weights(memory)
        return (
            (x[:, st.WP] - torch.tensor([[0.01, 0.01, 0.46]])).square().sum(-1) * w[:, 0]
            + (x[:, st.OP] - torch.tensor([[0.3, 0, 0.04]])).square().sum(-1) * w[:, 2]
            + memory[:, 0] * w[:, 1]
        ).sum()

    report = gradient_check(objective, torch.zeros(1, 12, dtype=torch.float64), epsilon=1e-4)
    assert report["finite"] and report["autodiff_norm"] > 0 and report["relative_error"] < 0.03, (
        report
    )
    env.close()


def test_replay_source_holdout_and_resets():
    replay = BatchedReplay(2, 16, "cpu")
    ids = torch.arange(2)
    ctx = torch.zeros(2, 20)
    geom = cube_geometry(2)
    replay.bind(ids, ctx, geom)
    s = st.initial_state(2)
    m = initial_task(s, torch.zeros(2))
    info = {k: torch.zeros(2, *shape) for k, shape in FIELDS.items() if k != "reward"}
    for t in range(8):
        before = s.clone()
        before[:, 0] = t
        after = before.clone()
        after[:, 0] = t + 1
        replay.add_batch(
            ids,
            before,
            after,
            torch.zeros(2, 12),
            torch.zeros(2, dtype=torch.bool),
            torch.tensor([t == 3, t == 3]),
            torch.ones(2, dtype=torch.bool),
            info,
            torch.tensor([0, 1]),
            torch.tensor([t, t]),
            m,
            m,
            torch.zeros(2),
        )
        replay.advance()
    for val in (False, True):
        b = replay.sample(64, 4, "cpu", history=3, validation=val)
        assert ((b["clip"] % 5 == 0) == val).all()
        assert ((b["states"][1:, :, 0] - b["states"][:-1, :, 0]) == 1).all()
        assert b["history"].shape == (64, 3, st.FEATURE_DIM + TASK_DIM)
    assert len(SnapshotBank()) == 0
    assert SnapshotBank().sample(1, 2) is None
    with pytest.raises(ValueError):
        check_checkpoint({"version": 1})


@pytest.mark.parametrize("substeps", [4, 10])
def test_warp_native_substep_contacts_and_dynamic_restore(scene, substeps):
    if not torch.cuda.is_available():
        pytest.skip("GPU 1 needed for Warp contact parity")
    native = HandObjectEnv(scene, substeps=substeps)
    warp = HandObjectEnv(scene, backend="warp", device="cuda:0", substeps=substeps)
    s = tabletop(native)
    warp.reset(s.to("cuda:0"))
    a = torch.zeros(1, 12)
    a[:, 6:] = -1
    for _ in range(15):
        x, ni = native.step(a)
        y, wi = warp.step(a.cuda())
    torch.testing.assert_close(ni["impulse"], wi["impulse"].cpu(), atol=4e-4, rtol=2e-2)
    torch.testing.assert_close(ni["normal_load"], wi["normal_load"].cpu(), atol=0.01, rtol=0.03)
    saved = warp.snapshot()
    x, _ = warp.step(a.cuda())
    warp.restore(saved)
    y, _ = warp.step(a.cuda())
    torch.testing.assert_close(x, y, atol=2e-4, rtol=2e-3)
    native.close()
    warp.close()


def test_joint_wm_fits_real_executed_target_window(scene):
    """Physics fitting regression, independent of any policy training run."""
    torch.manual_seed(13)
    env = HandObjectEnv(scene, num_envs=2)
    tabletop(env, 2)
    states = [env.state()]
    actions = []
    labels = []
    for _ in range(4):
        a = torch.rand(2, 12) * 0.2 - 0.1
        a[:, 6:] = -1
        nxt, info = env.step(a)
        states.append(nxt)
        actions.append(a)
        labels.append(info)
    wm = WorldModel(32)
    geometry = cube_geometry(2)
    context = env.context
    ss = torch.stack(states)
    aa = torch.stack(actions)
    options = dict(
        contacts=torch.stack([x["contacts"] for x in labels]),
        loads=torch.stack([x["normal_load"] for x in labels]),
        impulses=torch.stack([x["impulse"] for x in labels]),
        angular_impulses=torch.stack([x["angular_impulse"] for x in labels]),
        targets=torch.stack([x["targets"] for x in labels]),
    )
    failure = torch.zeros(4, 2)
    optimizer = torch.optim.Adam(wm.parameters(), lr=0.003)
    first = float(wm.window_loss(ss, aa, context, geometry, failure, **options)[0].detach())
    for _ in range(35):
        loss, _ = wm.window_loss(ss, aa, context, geometry, failure, **options)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        optimizer.step()
    final = float(wm.window_loss(ss, aa, context, geometry, failure, **options)[0].detach())
    assert final < first * 0.65, (first, final)
    env.close()


def test_parallel_interventions_share_initial_state_and_fit_wm(scene):
    from handmimic.interventions import CONTROL_NAMES, collect_interventions, paired_response_loss
    base = HandObjectEnv(scene)
    initial = tabletop(base)
    env = HandObjectEnv(scene, num_envs=len(CONTROL_NAMES))
    try:
        batch = collect_interventions(env, base.snapshot(), cube_geometry(), base.context, steps=2)
        for branch in batch["branches"].values():
            torch.testing.assert_close(branch["states"][0], initial)
        world = WorldModel(32)
        loss = paired_response_loss(world, batch)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in world.parameters() if p.grad is not None)
    finally:
        base.close()
        env.close()
