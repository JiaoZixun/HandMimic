"""Mathematical/physics regression checks, not short training experiments."""

from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
import importlib.util
import sys
import numpy as np
import mujoco
import pytest
import torch

from handmimic.origin_supermimic.config import Config
from handmimic.origin_supermimic.core import (
    WorldModel,
    Policy,
    Critic,
    Kinematics,
    OBS_DIM,
    GOAL_DIM,
    observation,
    flatten_history,
    goal_features,
    integrate,
    reward,
    state_error,
    terminated,
)
from handmimic.origin_supermimic.data import Library, ReturnSampler, derivatives
from handmimic.origin_supermimic.env import Environment, make_scene
from handmimic.origin_supermimic.learning import (
    frozen,
    gae_targets,
    objective,
    imagine,
    wm_loss,
)
from handmimic.origin_supermimic.replay import ReplayBuffer
from handmimic.origin_supermimic.runner import Runner
from handmimic.origin_supermimic.schedule import cosine_lr
from handmimic.models.state import initial_state
from handmimic.rotations import exp, mul, conj, log


def state(n=4):
    s = initial_state(n)[:, :37].clone()
    s[:, 7:19] = 0.25
    return s


def context(n=4):
    xi = torch.zeros(n, 16)
    xi[:, 0] = 1
    return xi


@pytest.fixture
def tracking_scene(scene, tmp_path):
    return make_scene(scene, tmp_path / "tracking.xml")


def test_paper_architecture_and_config():
    cfg = Config.load("configs/origin_supermimic_can_500.yaml")
    assert (cfg.iterations, cfg.num_envs, cfg.replay_steps) == (500, 4096, 1000)
    assert (cfg.wm_window, cfg.wm_batches, cfg.wm_batch_size) == (8, 10, 2048)
    assert (cfg.horizon, cfg.history, cfg.future_frames) == (32, 10, 10)
    assert (cfg.gamma, cfg.gae_lambda, cfg.utd) == (0.99, 0.95, 0.4)
    actor, wm, critic = Policy(), WorldModel(), Critic()

    def widths(m):
        return [x.out_features for x in m.net if isinstance(x, torch.nn.Linear)]

    assert widths(wm.dynamics) == [2048, 2048, 2048, 36]
    assert widths(actor.encoder) == [2048, 1024, 512, 256, 32]
    assert widths(actor.decoder) == [2048, 1024, 512, 256, 12]
    assert widths(critic.mlp) == [256, 128, 1]
    s, xi = state(2), context(2)
    obs = observation(s, torch.zeros(2, 12), xi)
    g = goal_features(s).repeat(1, 10)
    assert obs.shape == (2, OBS_DIM)
    assert g.shape == (2, GOAL_DIM * 10)
    a = actor(flatten_history(obs[None].expand(10, -1, -1)), g)
    assert a.shape == (2, 12)
    # Output must remain unbounded (no final tanh/clamp).
    with torch.no_grad():
        actor.decoder.net[-1].bias.fill_(3)
    assert actor(flatten_history(obs[None].expand(10, -1, -1)), g).min() > 2
    assert critic(s, g, xi).shape == (2,)


def test_zero_model_constant_velocity_and_derivatives():
    s = state(1)
    s[:, 19:22] = torch.tensor([[0.1, -0.2, 0.05]])
    s[:, 22:25] = torch.tensor([[0.1, -0.2, 0.3]])
    s[:, 25:] = 0.4
    sn = integrate(s, torch.zeros(1, 36))
    assert torch.allclose(sn[:, :3], s[:, :3] + 0.02 * s[:, 19:22])
    assert torch.allclose(sn[:, 7:19], s[:, 7:19] + 0.02 * s[:, 25:])
    assert torch.allclose(log(mul(conj(s[:, 3:7]), sn[:, 3:7])), 0.02 * s[:, 22:25], atol=1e-6)
    assert torch.allclose(state_error(sn, sn), torch.zeros(1, 36))
    wm = WorldModel(hidden=(32, 32))
    assert torch.allclose(wm(s, torch.zeros(1, 12), context(1)), sn)
    poses = state(6)
    t = torch.arange(6) * 0.02
    poses[:, 0] = t * 0.2
    poses[:, 3:7] = exp(torch.stack((t * 0, t * 0, t * 0.3), -1))
    poses[:, 7:19] += t[:, None] * 0.4
    derived = derivatives(poses.numpy(), 0.02)
    assert torch.allclose(derived[:, 19], torch.full((6,), 0.2), atol=1e-5)
    assert torch.allclose(derived[:, 24], torch.full((6,), 0.3), atol=1e-5)
    assert torch.allclose(derived[:, 25:], torch.full((6, 12), 0.4), atol=1e-5)


def test_history_layout_and_noise_contract():
    hist = torch.arange(10 * 2 * 54).reshape(10, 2, 54).float()
    flat = flatten_history(hist)
    assert torch.equal(flat[0, :180], hist[:, 0, :18].flatten())
    s, xi = state(2), context(2)
    prev = torch.randn(2, 12)
    clean, noisy = observation(s, prev, xi), observation(s, prev, xi, noise=True)
    assert torch.equal(clean[:, -12:], noisy[:, -12:])
    assert torch.equal(clean[:, :3], noisy[:, :3])
    xi[:, 1:13] = 0.01
    assert torch.allclose(
        observation(s, prev, xi)[:, 6:18] - clean[:, 6:18], torch.full((2, 12), 0.01)
    )


def test_table_a2_reward_and_original_termination():
    fk, s, a = Kinematics(), state(), torch.zeros(4, 12)
    terms = reward(s, a, a, s, fk)
    assert set(terms) == {
        "body_position",
        "body_orientation",
        "body_linear_velocity",
        "body_angular_velocity",
        "root_position",
        "root_orientation",
        "action_rate",
        "joint_limit",
    }
    assert torch.allclose(sum(terms.values()), torch.full((4,), 0.1), atol=1e-7)
    a[:, 0] = 2
    assert torch.allclose(
        reward(s, a, torch.zeros_like(a), s, fk)["action_rate"], torch.full((4,), -0.008)
    )
    displaced = s.clone()
    displaced[:, 0] += 2  # no XY failure in the paper
    assert not terminated(displaced, s).any()
    displaced[:, 2] += 0.251
    assert terminated(displaced, s).all()
    tilted = s.clone()
    tilted[:, 3:7] = exp(torch.tensor([[torch.pi, 0.0, 0.0]]).expand(4, -1))
    assert terminated(tilted, s).all()
    # Differentiability at exact matching rotations must not yield NaNs.
    s.requires_grad_(True)
    sum(
        reward(s, torch.zeros_like(a), torch.zeros_like(a), s.detach(), fk).values()
    ).sum().backward()
    assert torch.isfinite(s.grad).all()


def test_fk_link_pose_and_velocity_matches_mujoco(tracking_scene):
    cfg = Config(backend="native", device="cpu", num_envs=2)
    env = Environment(cfg, tracking_scene, evaluation=True)
    s = state(2)
    s[:, :3] = torch.tensor([0.02, 0.03, 0.35])
    s[:, 3:7] = exp(torch.tensor([[0.1, 0.2, -0.1], [0.2, -0.1, 0.5]]))
    s[:, 19:] = torch.randn(2, 18) * 0.2
    env.reset(s, torch.arange(2))
    fk = Kinematics()
    p, q, v, w = fk(env.state())
    for e, (m, d) in enumerate(zip(env.models, env.datas)):
        for i, name in enumerate(fk.names):
            bid = m.body(name).id
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, bid, velocity, 0)
            # mj_objectVelocity is at the body COM: translate to link origin.
            origin_v = velocity[3:] + np.cross(velocity[:3], d.xpos[bid] - d.xipos[bid])
            assert np.allclose(p[e, i].numpy(), d.xpos[bid], atol=2e-6), name
            assert abs(np.dot(q[e, i].numpy(), d.xquat[bid])) > 0.99999, name
            assert np.allclose(w[e, i].numpy(), velocity[:3], atol=2e-5), name
            assert np.allclose(v[e, i].numpy(), origin_v, atol=2e-5), name
    before = env.state()
    env.step(torch.zeros(2, 12))
    assert torch.isfinite(env.state()).all()
    assert torch.allclose(before[:, 19:], s[:, 19:])  # velocity not zeroed by RSI
    assert env.model.nq == 19 and env.model.nu == 6
    assert env.model.actuator_ctrllimited.sum() == 0
    env.close()


def test_replay_terminal_labels_no_cross_reset_and_executed_actions():
    b = ReplayBuffer(1, 16, 37, 12, 16, "cpu")
    ids = torch.tensor([0])
    s = state(1)
    a = torch.zeros(1, 12)
    for t in range(5):
        b.add(
            ids,
            s + t,
            a,
            a + 0.1,
            context(1),
            torch.ones(1),
            torch.zeros(1),
            torch.tensor([t]),
            ids,
            torch.tensor([False]),
            torch.tensor([t == 0]),
        )
    b.add(
        ids,
        s + 5,
        a,
        a,
        context(1),
        torch.zeros(1),
        torch.ones(1),
        torch.tensor([5]),
        ids,
        torch.tensor([True]),
        torch.tensor([False]),
    )
    b.end_episode(ids)
    b.add(
        ids,
        s + 100,
        a,
        a,
        context(1),
        torch.ones(1),
        torch.zeros(1),
        torch.tensor([0]),
        ids,
        torch.tensor([False]),
        torch.tensor([True]),
    )
    w = b.sample_windows(100, 3)
    assert torch.equal(w.states[-1] - w.states[0], torch.full((100, 37), 3.0))
    assert torch.allclose(w.a_exec, torch.full_like(w.a_exec, 0.1))
    assert (w.done[-1] == 1).any()
    starts = b.sample_starts(100, 10)
    assert torch.all((starts.hist_states.max(-1).values - starts.hist_states.min(-1).values) < 2)


def test_gae_objective_and_frozen_gradient_paths():
    r = torch.tensor([[1.0], [2.0]])
    d = torch.tensor([[0.2], [0.3]])
    v = torch.tensor([[4.0], [5.0], [6.0]])
    target = gae_targets(r, d, v, 0.9, 0.8)
    r1 = 2 + 0.9 * 0.7 * 6
    r0 = 1 + 0.9 * 0.8 * (0.2 * 5 + 0.8 * r1)
    assert torch.allclose(target, torch.tensor([[r0], [r1]]))
    d.requires_grad_(True)
    survival = torch.cat((torch.ones(1, 1), (1 - d).cumprod(0)))
    terminal = torch.tensor([3.0], requires_grad=True)
    J = objective(r, survival, terminal, 0.9)
    J.backward()
    assert terminal.grad.item() > 0 and (d.grad < 0).all()
    wm, critic = WorldModel(hidden=(8,)), Critic(future=2)
    s = state(2).requires_grad_(True)
    a = torch.randn(2, 12, requires_grad=True)
    # Make the regression exercise an actual action-response derivative.
    with torch.no_grad():
        wm.dynamics.net[-1].weight.normal_(0, 0.01)
    with frozen(wm, critic):
        sn = wm(s, a, context(2))
        critic(sn, goal_features(s).repeat(1, 2), context(2)).sum().backward()
    assert torch.isfinite(a.grad).all() and a.grad.abs().sum() > 0
    assert s.grad.abs().sum() > 0
    assert all(p.grad is None for p in wm.parameters())
    assert all(p.grad is None for p in critic.parameters())
    assert all(p.requires_grad for p in wm.parameters())


def test_return_sampler_mixture_and_horizon_update():
    lib = SimpleNamespace(
        num_bins=3,
        device="cpu",
        bin_start=torch.tensor([0, 50, 100]),
        bin_end=torch.tensor([50, 100, 150]),
        last=torch.full((150,), 149),
        starts=torch.tensor([0]),
        clip=torch.zeros(150, dtype=torch.long),
        frame_bin=torch.arange(150) // 50,
    )
    sampler = ReturnSampler(lib)
    assert sampler.sample(100).max() <= 147
    sampler.returns[0] = -10
    starts = sampler.sample(20000)
    assert (starts < 50).float().mean() > 0.55
    # Perfect 5-step clip-end return maps back to Gmax independently of short horizon.
    frames = torch.tensor([[0, 1, 2, 3, 4]])
    sampler.update(
        frames,
        torch.full((1, 5), 0.1),
        torch.tensor([5]),
        torch.tensor([False]),
        torch.tensor([True]),
    )
    assert abs(sampler.returns[0].item() - 10) < 1e-4
    assert cosine_lr(500, 500, 2e-4) == 6e-6


def test_public_reward_parity_when_checkout_available():
    source = Path("third_party/supermimic-upstream/src/supermimic/envs/mdp/rewards.py")
    if not source.exists():
        pytest.skip("optional pinned public checkout not installed")
    spec = importlib.util.spec_from_file_location("origin_reward_reference", source)
    public = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = public
    spec.loader.exec_module(public)
    fk, s, ref = Kinematics(), state(3), state(3)
    s[:, :3] += torch.randn(3, 3) * 0.03
    s[:, 3:7] = exp(torch.randn(3, 3) * 0.2)
    s[:, 19:] = torch.randn(3, 18) * 0.2
    a, prev = torch.randn(3, 12) * 0.1, torch.randn(3, 12) * 0.1
    p, q, v, w = fk(s)
    rp, rq, rv, rw = fk(ref)
    limits = fk.limits
    mid, half = limits.mean(-1), 0.45 * (limits[:, 1] - limits[:, 0])
    expected = public.tracking_reward_terms(
        robot_body_pos_w=p,
        robot_body_quat_w=q,
        robot_body_lin_vel_w=v,
        robot_body_ang_vel_w=w,
        ref_body_pos_w=rp,
        ref_body_quat_w=rq,
        ref_body_lin_vel_w=rv,
        ref_body_ang_vel_w=rw,
        anchor_index=0,
        action=a,
        prev_action=prev,
        joint_pos=s[:, 7:19],
        soft_limits=torch.stack((mid - half, mid + half), -1),
        cfg=public.TrackingRewardCfg(),
    )["total"]
    assert torch.allclose(sum(reward(s, a, prev, ref, fk).values()), expected, atol=2e-7)


def test_current_manifest_data_and_terminal_hold():
    cfg = Config.load("configs/origin_supermimic_can_500.yaml")
    if not Path(cfg.cache).exists():
        pytest.skip("external data cache not installed")
    libs = [Library(cfg, split, "cpu") for split in ("train", "val", "test")]
    assert [len(lib.sources) for lib in libs] == [20, 2, 4]
    for lib in libs:
        f = lib.starts + lib.lengths - 1
        goal = lib.window(f, 10).reshape(len(f), 10, GOAL_DIM)
        assert torch.equal(goal[:, 0], goal[:, -1])
        assert torch.isfinite(lib.states).all()
    assert not (set(libs[0].sources) & set(libs[-1].sources))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA regression requires physical GPU 1")
def test_warp_native_control_parity_and_domain_context(tracking_scene):
    cfg = Config(device="cpu", backend="native", num_envs=2)
    native = Environment(cfg, tracking_scene, evaluation=True)
    warp = Environment(
        replace(cfg, device="cuda:0", backend="warp"), tracking_scene, evaluation=True
    )
    s = state(2)
    s[:, :3] = torch.tensor([0.0, 0.0, 0.4])
    s[:, 19:22] = 0.03
    ids = torch.arange(2)
    native.reset(s, ids)
    warp.reset(s.cuda(), ids.cuda())
    assert torch.allclose(warp.state().cpu(), native.state(), atol=1e-5)
    a = torch.zeros(2, 12)
    a[:, 2] = 0.8
    for _ in range(3):
        sn = native.step(a)
        sw = warp.step(a.cuda()).cpu()
    assert torch.allclose(sn[:, :7], sw[:, :7], atol=4e-3)
    assert torch.allclose(sn[:, 19:25], sw[:, 19:25], atol=0.08)
    assert torch.allclose(warp.friction[:, :, 0], torch.ones_like(warp.friction[:, :, 0]))
    warp.close()
    native.close()


def test_real_replay_wm_and_checkpointed_bptt_gradients(tracking_scene):
    cfg = Config(
        device="cpu",
        backend="native",
        num_envs=2,
        history=3,
        future_frames=2,
        horizon=3,
        episode_steps=6,
        actor_batch_size=2,
        wm_batch_size=2,
    )
    # A tiny deterministic motion library is a regression fixture, not an experiment.
    s = state(12)
    s[:, 2] = 0.4
    s[:, 7:19] = 0.3
    lib = SimpleNamespace(
        device=torch.device("cpu"),
        states=s,
        num_bins=1,
        bin_start=torch.tensor([0]),
        bin_end=torch.tensor([12]),
        last=torch.full((12,), 11),
        starts=torch.tensor([0]),
        clip=torch.zeros(12, dtype=torch.long),
        frame_bin=torch.zeros(12, dtype=torch.long),
        fk=Kinematics(),
    )
    lib.bodies = lib.fk(s)
    lib.window = lambda frames, future: goal_features(
        s[torch.minimum(frames[:, None] + torch.arange(future), lib.last[frames, None])]
    ).flatten(1)
    lib.ref_bodies = lambda frames: tuple(x[frames] for x in lib.bodies)
    replay = ReplayBuffer(2, 40, 37, 12, 16, "cpu")
    runner = Runner(cfg, lib, tracking_scene, replay)
    actor, wm, critic = Policy(3, 2, hidden=(16, 16)), WorldModel(hidden=(16, 16)), Critic(2)
    try:
        for _ in range(10):
            runner.collect(actor)
        assert replay.window_mask(2).any()
        w = replay.sample_windows(4, 2)
        loss, metrics = wm_loss(wm, w, lib)
        loss.backward()
        assert torch.isfinite(loss)
        assert wm.dynamics.net[-1].weight.grad.abs().sum() > 0
        wm.zero_grad(set_to_none=True)
        start = replay.sample_starts(2, 3)
        # Checkpoint RNG replay must give the same gradient as ordinary BPTT.
        gradients = []
        for use_checkpoint in (False, True):
            torch.manual_seed(123)
            actor.zero_grad(set_to_none=True)
            with frozen(wm, critic):
                ro = imagine(
                    wm,
                    actor,
                    critic,
                    lib,
                    start,
                    replace(cfg, checkpoint_imagination=use_checkpoint),
                )
                J = objective(
                    ro["rewards"],
                    ro["survival"],
                    critic(ro["states"][-1], ro["goals"][-1], start.xi),
                    0.99,
                )
                (-J / cfg.horizon).backward()
            gradients.append(torch.cat([p.grad.flatten() for p in actor.parameters()]))
        assert torch.isfinite(gradients[0]).all()
        assert gradients[0].abs().sum() > 0
        assert torch.allclose(*gradients, atol=1e-7, rtol=1e-4)
        assert all(p.grad is None for p in wm.parameters())
        assert all(p.grad is None for p in critic.parameters())
    finally:
        runner.env.close()


def test_randomization_affects_real_model_not_only_context(tracking_scene):
    cfg = Config(device="cpu", backend="native", num_envs=2)
    env = Environment(cfg, tracking_scene, evaluation=False)
    s = state(2)
    env.reset(s, torch.arange(2))
    for i, m in enumerate(env.models):
        assert np.allclose(m.geom_friction[:, 0], float(env.xi[i, 0]))
        assert np.allclose(m.body_ipos[env.palm], (env.base_com + env.xi[i, 13:]).numpy())
    assert not torch.equal(env.state(), s)
    env.close()


def test_evaluation_full_coverage_no_task_metrics(tmp_path, tracking_scene):
    import json
    from dataclasses import asdict
    from handmimic.origin_supermimic.evaluate import evaluate

    cache = tmp_path / "cache"
    splits = {"train": ["s/train_a", "s/train_b"], "val": ["s/val"], "test": ["s/test"]}
    for split, sources in splits.items():
        (cache / split).mkdir(parents=True)
        for source in sources:
            np.savez(
                cache / split / (source.replace("/", "__") + ".npz"),
                object_id=1,
                source=source,
                dt=0.02,
                raw_states=state(5).numpy(),
                source_start=0,
            )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(object_id=1, splits=splits)))
    cfg = Config(
        cache=str(cache),
        manifest=str(manifest),
        scene=str(tracking_scene),
        device="cpu",
        backend="native",
        history=3,
        future_frames=2,
    )
    pack = tmp_path / "checkpoint.pt"
    actor = Policy(3, 2)
    torch.save(
        dict(
            format="origin-supermimic-v1",
            actor=actor.state_dict(),
            config=asdict(cfg),
            iteration=500,
            provenance=dict(git_revision="test_fixture"),
        ),
        pack,
    )
    report = evaluate(cfg, pack, tmp_path / "eval")
    assert report["status"] == "completed"
    assert {k: v["num_clips"] for k, v in report["splits"].items()} == dict(train=2, val=1, test=1)
    for r in report["splits"].values():
        for clip in r["clips"]:
            assert clip["normalized_return"] == clip["return_undiscounted"] / (
                0.1 * clip["reference_frames"]
            )
            assert clip["executed_steps"] == clip["reference_frames"] or clip["failed"]
            assert not any(k in str(clip) for k in ("affordance", "bearing", "grasp", "contact"))


@pytest.mark.skipif(
    __import__("os").getenv("HANDMIMIC_FULL_BPTT_TEST") != "1",
    reason="opt-in formal-shape GPU memory/gradient regression",
)
def test_formal_shapes_fit_gpu1_without_any_optimizer_step(tracking_scene):
    """Allocate 4096 worlds/replay and backprop 2048x8 WM,4096x32 actor; no training."""
    import json
    import time
    import os

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
    cfg = Config.load("configs/origin_supermimic_can_500.yaml")
    lib = Library(cfg, "train")
    env = Environment(cfg, tracking_scene, evaluation=False)
    replay = ReplayBuffer(4096, 1000, 37, 12, 16, cfg.device)
    frames = torch.randint(len(lib.states), (4096,), device=cfg.device)
    env.reset(lib.states[frames], torch.arange(4096, device=cfg.device))
    assert torch.isfinite(env.state()).all()
    assert torch.allclose(env.friction[:, :, 0], env.xi[:, :1].expand(-1, env.model.ngeom))
    assert torch.allclose(env.com[:, env.palm], env.base_com + env.xi[:, 13:])
    wm, actor, critic = (
        WorldModel().to(cfg.device),
        Policy().to(cfg.device),
        Critic().to(cfg.device),
    )
    t0 = time.monotonic()
    ss = env.state()[:2048].detach()
    states = [ss]
    for _ in range(8):
        ss = integrate(ss, torch.zeros(2048, 36, device=cfg.device))
        states.append(ss)
    window = SimpleNamespace(
        states=torch.stack(states),
        a_exec=torch.zeros(8, 2048, 12, device=cfg.device),
        xi=env.xi[:2048],
        frame=frames[:2048][None].expand(8, -1),
        done=torch.zeros(8, 2048, device=cfg.device),
    )
    loss, _ = wm_loss(wm, window, lib)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in wm.parameters() if p.grad is not None)
    wm.zero_grad(set_to_none=True)
    del window, states, loss
    start = SimpleNamespace(
        state=env.state(),
        frame=frames,
        xi=env.xi,
        prev_action=torch.zeros(4096, 12, device=cfg.device),
        hist_states=env.state()[None].expand(10, -1, -1),
        hist_actions=torch.zeros(10, 4096, 12, device=cfg.device),
    )
    with frozen(wm, critic):
        ro = imagine(wm, actor, critic, lib, start, cfg)
        J = objective(
            ro["rewards"], ro["survival"], critic(ro["states"][-1], ro["goals"][-1], start.xi), 0.99
        )
        (-J / 32).backward()
    assert all(torch.isfinite(p.grad).all() for p in actor.parameters())
    assert sum(float(p.grad.abs().sum()) for p in actor.parameters()) > 0
    assert all(p.grad is None for p in wm.parameters())
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    stats = dict(
        status="passed",
        physical_gpu=1,
        worlds=4096,
        replay_steps=1000,
        wm_batch=2048,
        wm_window=8,
        actor_batch=4096,
        horizon=32,
        optimizer_steps=0,
        formal_training_started=False,
        elapsed_seconds=time.monotonic() - t0,
        torch_peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        device_free_gib=free / 2**30,
        device_total_gib=total / 2**30,
    )
    print(json.dumps(stats), flush=True)
    Path("artifacts/origin_supermimic_gpu_regression_20261109.json").write_text(
        json.dumps(stats, indent=2)
    )
    env.close()
    del replay


def test_learner_optimizer_schedule_on_synthetic_replay(monkeypatch):
    """Exercise all update wiring with mocked step(), without optimizing a policy."""
    from unittest.mock import Mock
    from handmimic.origin_supermimic.learning import Learner
    from handmimic.origin_supermimic.replay import StartBatch

    cfg = Config(
        device="cpu",
        backend="native",
        num_envs=4,
        history=3,
        future_frames=2,
        horizon=3,
        wm_batches=10,
        wm_batch_size=4,
        actor_batch_size=4,
    )
    s, xi = state(4), context(4)
    fk = Kinematics()
    lib = SimpleNamespace(states=s, fk=fk, last=torch.full((4,), 3))
    lib.ref_bodies = lambda frames: tuple(x[frames] for x in fk(s))
    lib.window = lambda frames, n: goal_features(s[frames]).repeat(1, n)
    wm, actor, critic = WorldModel(hidden=(16,)), Policy(3, 2, hidden=(16,)), Critic(2)
    learner = Learner(cfg, wm, actor, critic, lib)
    for opt in (learner.wm_opt, learner.actor_opt, learner.critic_opt):
        monkeypatch.setattr(opt, "step", Mock())
    start = StartBatch(
        state=s,
        xi=xi,
        frame=torch.zeros(4, dtype=torch.long),
        prev_action=torch.zeros(4, 12),
        hist_states=s[None].expand(3, -1, -1),
        hist_actions=torch.zeros(3, 4, 12),
    )
    windows = SimpleNamespace(
        states=s[None].expand(9, -1, -1),
        xi=xi,
        a_exec=torch.randn(8, 4, 12) * 0.1,
        done=torch.zeros(8, 4),
        frame=torch.zeros(8, 4, dtype=torch.long),
    )
    replay = SimpleNamespace(sample_starts=lambda n, h: start, sample_windows=lambda n, k: windows)
    learner.set_lr(1e-4)
    wm_metrics = learner.fit_wm(replay)
    pi_metrics = learner.improve_policy(replay)
    assert learner.wm_opt.step.call_count == 10
    assert learner.actor_opt.step.call_count == 1
    assert learner.critic_opt.step.call_count == 20
    assert np.isfinite(list(wm_metrics.values())).all()
    assert np.isfinite(list(pi_metrics.values())).all()
    assert all(
        opt.param_groups[0]["lr"] == 1e-4
        for opt in (learner.wm_opt, learner.actor_opt, learner.critic_opt)
    )
