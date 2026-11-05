import numpy as np
import torch
from handmimic.envs.physics import HandObjectEnv
from handmimic.models import state as st, WorldModel
from handmimic.robot import InspireKinematics, TIP_LINKS, JOINT_NAMES
from handmimic.rotations import exp, log, mul, conj
from handmimic.replay import Replay
from handmimic.rewards import Rewards


def test_fk_matches_mujoco_for_root_and_all_fingers(scene):
    env = HandObjectEnv(scene)
    s = st.initial_state(1)
    s[:, st.WQ] = exp(torch.tensor([[0.3, -0.5, 0.7]]))
    kin = InspireKinematics()
    expanded = kin.expand(torch.tensor([[0.4, 0.3, 0.5, 0.6, 0.7, 0.8]]))
    s[:, st.Q] = torch.stack([expanded[j] for j in JOINT_NAMES], -1)
    env.reset(s)
    tips = kin.fingertip_positions(s[:, st.WP], s[:, st.WQ], s[:, st.Q])[0]
    true = np.stack([env.datas[0].xpos[env.model.body(t).id] for t in TIP_LINKS])
    np.testing.assert_allclose(tips.numpy(), true, atol=2e-7)
    # Full state roundtrip includes wxyz quaternions, mimic joints and object.
    np.testing.assert_allclose(env.state()[0, :19].numpy(), s[0, :19].numpy(), atol=1e-7)


def test_exact_actuator_memory_and_rotation_gradients(scene):
    env = HandObjectEnv(scene)
    s = st.initial_state(1)
    s[:, st.OP] = torch.tensor([[0.3, 0, 0.022]])
    env.reset(s)
    before = env.state()
    a = torch.tensor([[0.4, -0.3, 0.2, 0.1, -0.2, 0.3, 0.1, -0.4, 0.3, 0.2, 0.1, -0.2]])
    true, _ = env.step(a)
    pred = st.integrate(before, torch.zeros(1, st.DELTA_DIM), a)
    torch.testing.assert_close(true[:, 50:], pred[:, 50:], atol=1e-7, rtol=1e-6)
    assert st.features(pred).shape[-1] == st.FEATURE_DIM
    # Small angle and quaternion sign equivalence must have finite derivatives.
    r = torch.zeros(1, 3, requires_grad=True)
    log(exp(r)).sum().backward()
    assert torch.isfinite(r.grad).all()
    torch.testing.assert_close(log(mul(conj(s[:, st.WQ]), -s[:, st.WQ])), torch.zeros(1, 3))


def test_multistep_world_model_overfits_actual_physics(scene):
    torch.set_num_threads(2)
    torch.manual_seed(4)
    env = HandObjectEnv(scene, num_envs=4)
    s = st.initial_state(4)
    s[:, st.OP] = torch.tensor([0.3, 0, 0.022])
    env.reset(s)
    states = [env.state()]
    actions = []
    contacts = []
    for _ in range(16):
        a = torch.rand(4, 12) * 0.4 - 0.2
        nxt, info = env.step(a)
        states.append(nxt)
        actions.append(a)
        contacts.append(info["contacts"])
    states = torch.stack(states)
    actions = torch.stack(actions)
    contacts = torch.stack(contacts)
    # Fixed nontrivial windows, not synthetic targets produced by this WM.
    ss = torch.cat([states[i : i + 5] for i in range(0, 12, 4)], 1)
    aa = torch.cat([actions[i : i + 4] for i in range(0, 12, 4)], 1)
    cc = torch.cat([contacts[i : i + 4] for i in range(0, 12, 4)], 1)
    wm = WorldModel(64)
    ctx = torch.ones(12, 12)
    geom = torch.zeros(12, 192)
    fails = torch.zeros(4, 12)
    opt = torch.optim.Adam(wm.parameters(), lr=0.003)
    with torch.no_grad():
        _, m0 = wm.window_loss(ss, aa, ctx, geom, fails, cc)
    for _ in range(120):
        loss, _ = wm.window_loss(ss, aa, ctx, geom, fails, cc)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        opt.step()
    _, m1 = wm.window_loss(ss, aa, ctx, geom, fails, cc)
    assert m1["wm_kstep"] < m0["wm_kstep"] * 0.6, (m0, m1)
    a = aa[0].clone().requires_grad_()
    wm.step(ss[0], a, ctx, geom)[:, :50].square().sum().backward()
    assert a.grad.isfinite().all() and a.grad.abs().sum() > 0


def test_replay_keeps_episode_boundaries_and_rejects_invalid():
    replay = Replay(100, seed=1)
    for sentinel in (1.0, 9.0):
        s = st.initial_state(6)
        s[:, 0] = sentinel
        replay.add(s, torch.zeros(5, 12), torch.zeros(5), 0, 0, torch.zeros(12), torch.zeros(192))
    sample = replay.sample(128, 4, "cpu")
    assert (sample["states"][:, :, 0] == sample["states"][0, :, 0]).all()
    bad = st.initial_state(2)
    bad[1, 0] = float("nan")
    import pytest

    with pytest.raises(ValueError):
        replay.add(bad, torch.zeros(1, 12), torch.zeros(1), 0, 0, torch.zeros(12), torch.zeros(192))


def test_object_task_and_actual_opposed_contact_gate():
    reward = Rewards()
    s = st.initial_state(2)
    s[:, st.OP] = torch.tensor([0.0, 0.0, 0.05])
    r = s.clone()
    r[1, st.OP] += torch.tensor([0.2, 0.0, 0.0])
    ref = dict(
        states=r,
        contacts=torch.ones(2, 5),
        phase=torch.tensor([[0.0, 0.0, 1.0, 0.0]]).expand(2, -1),
        anchors=torch.zeros(2, 5, 3),
    )
    a = torch.zeros(2, 12)
    _, terms = reward(s, a, ref, contact_support=torch.zeros(2, 5))
    assert terms["object_pos"][0] > terms["object_pos"][1]
    assert torch.equal(terms["grasp"], torch.zeros(2))
    # Task score must yield gradients to imagined object motion.
    x = s.clone()
    x[0, st.OP] += torch.tensor([0.01, 0.0, 0.0])
    x.requires_grad_()
    v, _ = reward(x, a, ref, contact_support=torch.ones(2, 5))
    v.sum().backward()
    assert x.grad.isfinite().all() and x.grad[:, st.OP].abs().sum() > 0


def test_warp_and_native_free_wrist_state_control_parity(scene):
    import pytest
    import os

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for MJLab backend parity")
    native = HandObjectEnv(scene)
    device = os.getenv("HANDMIMIC_TEST_DEVICE", "cuda:1")
    warp = HandObjectEnv(scene, backend="warp", device=device)
    s = st.initial_state(1)
    s[:, st.OP] = torch.tensor([0.3, 0, 0.022])
    native.reset(s)
    warp.reset(s.to(device))
    torch.manual_seed(6)
    for _ in range(12):
        a = torch.rand(1, 12) * 0.4 - 0.2
        x, ni = native.step(a)
        y, wi = warp.step(a.to(device))
        assert ni["valid"].all() and wi["valid"].all()
    np.testing.assert_allclose(x[:, :19].numpy(), y[:, :19].cpu().numpy(), atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(x[:, 37:44].numpy(), y[:, 37:44].cpu().numpy(), atol=2e-3)
    torch.testing.assert_close(x[:, 50:], y[:, 50:].cpu(), atol=1e-7, rtol=1e-6)
