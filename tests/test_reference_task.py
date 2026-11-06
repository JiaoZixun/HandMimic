"""Reference provenance, physical starts and continuous clock interpolation."""

import numpy as np
import torch
import pytest
from handmimic.data.derived import derive_reference, geometry_assets
from handmimic.data.library import MotionLibrary, future_goals
from handmimic.models import state as st, Actor
from handmimic.interaction import initial_task, policy_features, TAU
from handmimic.models.policy import GOAL_DIM
from handmimic.schema import CACHE_VERSION
from handmimic.config import Config, Paths
from handmimic.trainer import Runner, Trainer, policy_action, frozen
from handmimic.rotations import exp


@pytest.fixture
def cache(scene, tmp_path):
    import shutil
    import trimesh

    root = tmp_path / "cache"
    obj = root / "objects" / "1"
    obj.mkdir(parents=True)
    shutil.copy(scene, obj / "scene.xml")
    geometry_assets(trimesh.creation.box((0.04, 0.04, 0.04)), obj)
    count = 20
    s = st.initial_state(count)
    s[:, st.OP] = torch.tensor([0.3, 0, 0.02])
    s[:, st.WP] = torch.tensor([0.0, 0, 0.4])
    s[:, st.WQ] = exp(torch.tensor([[torch.pi / 2, 0.0, 0.0]])).expand(count, -1)
    s[:, st.TQ] = s[:, st.WQ]
    s[:, st.TP] = s[:, st.WP]
    s[:, st.OP][:, 0] += torch.linspace(0, 0.04, count)
    contact = np.zeros((count, 5), np.float32)
    contact[5:] = 0.7
    derived = derive_reference(
        dict(
            states=s.numpy(),
            anchors=np.zeros((count, 5, 3), np.float32),
            contacts=contact,
            phase=np.zeros((count, 4), np.float32),
            object_id=1,
            dt=0.02,
        ),
        obj / "scene.xml",
        0.02,
    )
    train = root / "train"
    train.mkdir()
    for i in range(6):
        np.savez_compressed(train / f"{i}.npz", **derived)
    return root


def test_reference_is_c1_and_clock_has_gradient(cache):
    lib = MotionLibrary(cache)
    ids = torch.tensor([0])
    tau = torch.tensor([7.2], requires_grad=True)
    ref = lib.at(ids, tau)
    torch.autograd.grad(ref["states"][:, st.OP].sum(), tau)[0].abs().min() > 0
    gradients = []
    for time in (6.9999, 7.0001):
        x = torch.tensor([time], requires_grad=True)
        y = lib.at(ids, x)["states"][:, st.OP].sum()
        gradients.append(torch.autograd.grad(y, x)[0])
    torch.testing.assert_close(gradients[0], gradients[1], atol=2e-5, rtol=0.02)
    endpoint = (lib.lengths[ids] - 1).float().requires_grad_()
    final = lib.at(ids, endpoint)["states"][:, st.OP].sum()
    torch.testing.assert_close(torch.autograd.grad(final, endpoint)[0], torch.zeros_like(endpoint))
    s = lib.clips[0]["approach_states"][:1]
    m = initial_task(s, lib.grasp_frames[:1])
    m[:, TAU] = 7.2
    goals = future_goals(lib, s, ids, m, 10)
    assert goals.shape == (1, 10, GOAL_DIM)
    actor = Actor(32, 3, 10)
    hist = policy_features(s, m)[:, None].expand(-1, 3, -1)
    g = torch.tensor(
        np.concatenate(
            (np.load(cache / "objects/1/points.npy"), np.load(cache / "objects/1/normals.npy")), -1
        ).reshape(1, -1)
    )
    a = policy_action(actor, s, hist, goals, g, lib.reference(ids, m), task=m)
    # Initialization leaves fingers open and full policy output can span their ranges.
    assert (a[:, 6:] < -0.9).all()
    with frozen(actor):
        assert not any(p.requires_grad for p in actor.parameters())
    assert all(p.requires_grad for p in actor.parameters())


def test_runner_static_bank_and_targets_are_versioned(cache):
    cfg = Config(
        paths=Paths(cache=str(cache)),
        device="cpu",
        backend="native",
        num_envs=2,
        collect_steps=4,
        wm_window=4,
        hidden=32,
        history=3,
        future_frames=2,
    )
    lib = MotionLibrary(cache)
    runner = Runner(cfg, lib, 1, 2)
    runner.reset(torch.arange(2), start_frame=0, clip_ids=torch.tensor([0, 1]))
    assert (runner.env.clearance(runner.env.state()) < 0.002).all()
    assert runner.task[:, 1].sum() == 0
    assert len(runner.snapshots) == 0
    # Exercise the changed replay/controller/BPTT interface as a unit, without
    # creating an experimental run, checkpoint, or a short training job.
    from handmimic.replay import BatchedReplay, ValidationReplay
    from handmimic.models import WorldModel, Critic
    from handmimic.rewards import Rewards

    replay = BatchedReplay(2, 8, "cpu")
    runner.replay_ids = torch.arange(2)
    replay.bind(runner.replay_ids, runner.context, runner.geometry)
    actor = Actor(32, cfg.history, cfg.future_frames)
    runner.collect(actor, Rewards(), replay, None, 0)
    trainer = Trainer.__new__(Trainer)
    trainer.cfg = cfg
    trainer.lib = lib
    trainer.device = "cpu"
    trainer.replay = replay
    trainer.actor = actor
    trainer.wm = WorldModel(32)
    trainer.critic = Critic(32, cfg.history, cfg.future_frames)
    trainer.oa = torch.optim.Adam(actor.parameters(), lr=0.0001)
    trainer.oc = torch.optim.Adam(trainer.critic.parameters(), lr=0.0001)
    trainer.reward = Rewards()
    trainer.trust = torch.zeros(3)
    trainer.imagination_horizon = 2
    trainer.actor_updates_done = 0
    cfg.actor_batch_size = 2
    cfg.actor_updates = 1
    result = trainer.actor_update(0)
    assert np.isfinite(result["actor_grad"]) and result["actor_grad"] > 0
    trainer.ow = torch.optim.Adam(trainer.wm.parameters(), lr=0.0001)
    trainer.validation = ValidationReplay(replay)
    trainer.runners = [runner]
    trainer.action_trust = torch.zeros(3)
    trainer.wm_updates_done = 0
    cfg.wm_updates = 1
    cfg.wm_batch_size = 2
    cfg.batch_size = 2
    cfg.horizon = 4
    metrics = trainer.wm_update()
    assert np.isfinite(metrics["wm_loss"])
    assert ((trainer.trust >= 0) & (trainer.trust <= 1)).all()
    assert trainer.wm_updates_done == 1
    runner.env.close()
    with np.load(cache / "train/0.npz") as d:
        assert int(d["version"]) == CACHE_VERSION
        assert "raw_states" in d and "swept_clearance" in d
        for name, shape in (("intent_anchor", (20, 5, 3)),
                            ("intent_normal", (20, 5, 3)),
                            ("intent_radius", (20, 5)),
                            ("intent_confidence", (20, 5)),
                            ("intent_phase", (20, 4)),
                            ("intent_opposition", (20,))):
            assert d[name].shape == shape
        assert not bool(d["effect_spatial_modified"])
