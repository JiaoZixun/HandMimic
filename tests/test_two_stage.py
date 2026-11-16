"""Protocol regressions; these tests never launch a policy-training experiment."""

from copy import deepcopy
from types import SimpleNamespace
from handmimic.two_stage.replay import WindowReplay
from handmimic.two_stage.task import BEARING_RUN, SEGMENT, PROGRESS, MAX_HOLD

import numpy as np
import pytest
import torch

from handmimic.models import state as st
from handmimic.rotations import exp
from handmimic.two_stage.config import TwoStageConfig
from handmimic.two_stage.data import (
    resample_pose,
    contact_intervals,
    extract_patches,
    candidates_for_hand,
    ablate_candidates,
)
from handmimic.two_stage.policy import ContactPolicy, observation, gae, gaussian_log_prob, ppo_loss
from handmimic.two_stage.env import TwoStageEnv, assistance_wrench
from handmimic.two_stage.surface import FunctionalSurface, classify_local
from handmimic.two_stage.task import (
    initial_task,
    update_task,
    bearing_condition,
    contact_condition,
    release_strength,
    COMMON,
    RELEASE_TIME,
    transition_reward,
)
from handmimic.two_stage.validation import informative_ranking, gate_report
from handmimic.two_stage.evaluate import summarize
from handmimic.two_stage.world import ContactWorld


@pytest.fixture
def cfg(tmp_path):
    return TwoStageConfig(
        device="cpu",
        backend="native",
        cache=str(tmp_path),
        num_envs=2,
        hidden=32,
        history=2,
        batch_size=2,
        collect_steps=8,
        replay_capacity=32,
        patch_samples=4,
        wm_window=8,
    )


@pytest.fixture
def surface(cfg):
    # Known material points on each link; normals and P/D are independent.
    names = [
        "thumb_distal",
        "index_intermediate",
        "middle_intermediate",
        "ring_intermediate",
        "pinky_intermediate",
        "hand_base_link",
    ]
    points = []
    normals = []
    links = []
    partition = []
    for r in range(18):
        for side in range(3):
            points.append([0.002 * (r % 3), 0.001 * side, 0])
            normals.append([0, 0, 1] if side == 0 else [0, 0, -1] if side == 2 else [1, 0, 0])
            links.append(r // 3)
            w = np.zeros(54, np.float32)
            w[3 * r + side] = 1
            partition.append(w)
    np.savez_compressed(
        f"{cfg.cache}/surface_inspire.npz",
        schema_version="functional_surface_v2",
        link_names=names,
        sample_points=np.array(points, np.float32),
        sample_normals=np.array(normals, np.float32),
        sample_links=np.array(links),
        sample_surface_partition=np.array(partition),
        supported_mask=np.ones(54, bool),
    )
    return FunctionalSurface(cfg.cache, samples_per_region=2)


class LinearPath:
    lengths = torch.tensor([3, 3])

    def segment(self, ids, index, task):
        p0 = task[:, 13:16].clone()
        p1 = p0.clone()
        p0[:, 0] += 0.05 * index
        p1[:, 0] += 0.05 * (index + 1)
        q = task[:, 16:20]
        return p0, q, p1, q


def evidence(n=2, substeps=4):
    load = torch.zeros(n, 54)
    load[:, 0] = 0.8
    load[:, 9] = 0.8
    impulse = torch.zeros(n, 7, 3)
    impulse[:, 0, 2] = 0.01
    impulse[:, 1, 2] = 0.01
    return dict(
        surface_load=load,
        target_surface_load=load.clone(),
        target_common_fraction=torch.ones(n),
        surface_common_fraction=torch.ones(n),
        relative_contact_speed=torch.zeros(n),
        peak_load=torch.ones(n, 7),
        normal_load=torch.ones(n, 7),
        impulse=impulse,
        angular_impulse=torch.zeros(n, 7, 3),
        slip=torch.zeros(n, 7),
        contacts=torch.ones(n, 7),
        penetration=torch.zeros(n),
        hand_table=torch.zeros(n),
        self_collision_load=torch.zeros(n),
        weight=torch.ones(n),
        opposed=torch.ones(n),
        clearance=torch.full((n,), 0.03),
        assistance_strength=torch.zeros(n),
        assistance_wrench=torch.zeros(n, 6),
        object_fixed=torch.zeros(n, dtype=torch.bool),
        valid=torch.ones(n, dtype=torch.bool),
    )


def test_pose_synchronization_preserves_source_rotation_and_clock():
    from scipy.spatial.transform import Rotation

    p = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
    p[1, 0, 3] = 1
    p[1, :3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    out = resample_pose([10, 11], p, np.array([10.0, 10.5, 11.0]))
    assert out[1, 0, 3] == 0.5
    np.testing.assert_allclose(
        Rotation.from_matrix(out[1, :3, :3]).as_rotvec(), [0, 0, np.pi / 4], atol=1e-6
    )
    with pytest.raises(ValueError):
        resample_pose([10, 11], p, [9, 10])


def test_persistent_palmar_patches_exclude_dorsal_and_isolated_frame(cfg):
    points = np.array([[0, 0, 0], [0.001, 0, 0], [0.1, 0, 0]], np.float32)
    normals = np.tile([0, 0, 1], (3, 1))
    field = np.zeros((6, 3, 54), np.float32)
    field[:4, :2, 0] = 0.8
    field[:, 2, 2] = 1
    field[5, 0, 9] = 1
    edges = extract_patches(field, points, normals, np.arange(6) / 30, cfg)
    assert len(edges) == 1 and edges[0]["region"] == 0
    assert set(edges[0]["ids"]) == {0, 1}
    assert contact_intervals(field, np.arange(6) / 30) == [(0, 0, 4, 0.0, 0.1)]


def test_missing_finger_support_and_functional_substitution(cfg):
    edge = dict(
        region=3,
        start=0,
        end=3,
        t0=0,
        t1=0.1,
        ids=np.array([0]),
        weights=np.ones(1),
        confidence=0.8,
    )
    field = np.zeros((3, 1, 54), np.float32)
    field[:, :, 18] = 0.8
    sample = np.eye(54, dtype=np.float32)
    support = np.ones(54, bool)
    support[36:45] = False
    _, ids, mapping, confidence, reachable = candidates_for_hand(
        [edge], field, sample, support, cfg
    )
    assert mapping[6] == 3 and reachable[6]
    assert (ids[12:15] == -1).all() and (confidence[12:15] == 0).all()
    strict = deepcopy(cfg)
    strict.candidate_mode = "strict"
    assert candidates_for_hand([edge], field, sample, support, strict)[2][6] == -1


def test_e0_ablation_keeps_ids_geometry_and_destination_reachability_consistent(cfg):
    patch = np.zeros((18, 4, 7), np.float32)
    ids = np.full((18, 4), -1)
    mapping = np.full(18, -1)
    confidence = np.zeros(18)
    reachable = np.zeros(18, bool)
    for r, point in ((0, 2), (3, 5)):
        patch[r, 0] = [point, 0, 0, 0, 0, 1, 1]
        ids[r, 0], mapping[r], confidence[r], reachable[r] = point, r, 0.8, True
    actual = np.zeros((3, 6, 54))
    actual[:, 2, 0] = actual[:, 5, 9] = 0.8
    support = np.ones(54, bool)
    support[36:45] = False
    args = (patch, ids, mapping, confidence, reachable)
    shuffled = ablate_candidates(*(x.copy() for x in args), actual, support, "shuffled")
    assert shuffled[1][0, 0] == 5 and shuffled[0][0, 0, 0] == 5
    assert not shuffled[4][[0, 3]].any()
    union = ablate_candidates(*(x.copy() for x in args), actual, support, "union")
    valid = union[1] >= 0
    np.testing.assert_array_equal(union[0][..., 0][valid], union[1][valid])
    assert (union[1][12:15] == -1).all() and union[4][[0, 3]].all()


def test_near_feedback_stops_loaded_digits_and_fast_relative_contacts(cfg):
    policy = ContactPolicy(cfg)
    state = st.initial_state(2)
    task = initial_task(state)
    patches = torch.zeros(2, 18, 4, 7)
    info = evidence()
    info["relative_contact_speed"][1] = 0.2
    _, target, _ = policy.execute(
        state,
        task,
        torch.zeros(2, 21),
        patches,
        torch.zeros(2, 18),
        feedback=True,
        feedback_info=info,
    )
    # Thumb/index are loaded; the remaining flexion drives can close slowly.
    torch.testing.assert_close(target[0, 7:10], state[0, st.TJ][:3])
    assert (target[0, 10:] > state[0, st.TJ][3:]).all()
    torch.testing.assert_close(target[1], state[1, 50:63])


def test_a_reward_ranks_slow_correct_handover_above_wait_and_dorsal_impact(cfg):
    class FlatGeometry:
        def patch_geometry(self, state, patches, confidence):
            return state.new_full((2, 18), 0.03), state.new_zeros(2, 18)

    state = st.initial_state(2)
    task = initial_task(state)
    events = dict(
        terminated=torch.zeros(2, dtype=torch.bool),
        handover=torch.zeros(2, dtype=torch.bool),
        success=torch.zeros(2, dtype=torch.bool),
        bearing=torch.zeros(2, dtype=torch.bool),
    )
    rewards = []
    for branch in ("wait", "dorsal_impact", "handover"):
        info, event = evidence(), {k: v.clone() for k, v in events.items()}
        if branch != "handover":
            info["target_surface_load"].zero_()
        if branch == "dorsal_impact":
            info["peak_load"][:] = 20
            info["penetration"][:] = 0.01
        if branch == "handover":
            event["handover"][:] = True
        reward, _ = transition_reward(
            FlatGeometry(),
            state,
            state,
            task,
            task,
            info,
            event,
            torch.zeros(2, 18, 4, 7),
            torch.ones(2, 18),
            cfg,
        )
        rewards.append(reward)
    assert (rewards[2] > rewards[0]).all() and (rewards[0] > rewards[1]).all()


def test_collision_mapping_rejects_backface_and_unmapped_geometry():
    atlas = dict(
        body=np.array([2, 2]),
        points=np.array([[0, 0, 0.005], [0, 0, -0.005]]),
        normals=np.array([[0, 0, 1], [0, 0, -1]]),
        partition=np.eye(54)[[0, 2]],
        max_distance=0.02,
    )
    assert classify_local([0, 0, -0.005], [0, 0, -1], 2, atlas) == (2, 1.0)
    assert classify_local([0, 0, -0.005], [0, 0, -1], 3, atlas) == (-1, 0.0)
    assert classify_local([1, 0, 0], [0, 0, 1], 2, atlas) == (-1, 0.0)


def test_handover_requires_sustained_common_low_impact_and_closure(cfg):
    state = st.initial_state(2)
    task = initial_task(state)
    info = evidence()
    for k in range(6):
        task, events = update_task(state, state, task, info, LinearPath(), torch.arange(2), cfg)
        assert bool(events["handover"][0]) == (k == 5)
    info["target_common_fraction"][:] = 0  # sequential contacts cannot certify opposition
    task, events = update_task(state, state, task, info, LinearPath(), torch.arange(2), cfg)
    assert task[:, COMMON].sum() == 0 and not events["handover"].any()
    info = evidence()
    info["relative_contact_speed"][0] = 0.2
    assert not contact_condition(state, info, cfg)[0]
    info = evidence()
    info["surface_load"][:] = 0
    info["surface_load"][:, 2] = 2
    info["surface_load"][:, 11] = 2
    assert not bearing_condition(info, cfg).any()


def test_assisted_airborne_and_table_push_never_certify_bearing(cfg):
    info = evidence()
    assert bearing_condition(info, cfg).all()
    info["assistance_strength"][:] = 0.01
    assert not bearing_condition(info, cfg).any()
    info["assistance_strength"].zero_()
    info["impulse"][:, :6, 2] = 0
    assert not bearing_condition(info, cfg).any()
    info = evidence()
    info["normal_load"][:] = 0
    info["surface_load"][:] = 0
    assert not bearing_condition(info, cfg).any()
    info = evidence()
    info["surface_common_fraction"][:] = 0  # P contacts must coexist, too.
    assert not bearing_condition(info, cfg).any()


def test_release_has_force_torque_limits_exact_zero_and_preserves_velocity(cfg):
    state = st.initial_state(2)
    anchor = state[:, 37:44].clone()
    anchor[:, 2] += 0.1
    anchor[:, 3:] = exp(torch.tensor([[0.0, 0, 1.0], [0, 0, 1.0]]))
    wrench = assistance_wrench(state, anchor, torch.tensor([1.0, 0.0]), cfg)
    assert wrench[0, :3].norm() <= cfg.assistance_force_limit + 1e-6
    assert wrench[0, 3:].norm() <= cfg.assistance_torque_limit + 1e-6
    assert wrench[1].abs().sum() == 0
    cfg.release_mode = "decay"
    task = initial_task(state, 1)
    task[:, RELEASE_TIME] = torch.tensor([0.0, 2.0])
    torch.testing.assert_close(release_strength(task, cfg), torch.tensor([1.0, 0.0]))


def test_gae_bootstraps_time_limit_but_not_terminal_or_reset():
    reward = torch.zeros(2, 2)
    values = torch.zeros(2, 2)
    nxt = torch.ones(2, 2) * 2
    terminated = torch.tensor([[True, False], [False, False]])
    truncated = torch.tensor([[False, True], [False, False]])
    adv, _ = gae(reward, values, nxt, terminated, truncated, 0.9, 0.95)
    assert adv[0, 0] == 0 and adv[0, 1] == pytest.approx(1.8)


def test_ppo_uses_identical_sample_log_prob_and_masks_missing_regions(cfg):
    policy = ContactPolicy(cfg)
    state = st.initial_state(2)
    task = initial_task(state, 1)
    history = observation(state, task)[:, None].repeat(1, cfg.history, 1)
    patches = torch.zeros(2, 18, cfg.patch_samples, 7)
    confidence = torch.zeros(2, 18)
    support = torch.ones(2, 54, dtype=torch.bool)
    support[:, 36:45] = False
    future = torch.zeros(2, 28)
    action, raw, old, value = policy.sample(history, patches, confidence, support, future)
    new, entropy, new_value = policy.evaluate(history, patches, confidence, support, future, raw)
    torch.testing.assert_close(new, old)
    assert ((new - old).exp() == 1).all() and action.abs().max() <= 1
    loss = ppo_loss(new, old.detach(), torch.ones(2), new_value, torch.zeros(2), entropy, cfg)
    loss.backward()
    assert policy.mean.weight.grad.abs().sum() > 0
    saturated = torch.ones(2, 21) * 20
    from torch.distributions import Normal

    assert (
        gaussian_log_prob(
            Normal(torch.zeros_like(saturated), torch.ones_like(saturated)), saturated
        )
        .isfinite()
        .all()
    )


def test_wm_trust_requires_informative_pairs_and_all_horizons(cfg):
    rank = informative_ranking(torch.zeros(5, 3), torch.ones(5, 3))
    assert rank["informative_count"] == 0 and rank["accuracy"] is None
    errors = {str(h): dict(wm=0.1, stationary=0.2, constant_velocity=0.3) for h in (1, 4, 8)}
    assert not gate_report(errors, rank, cfg)["accepted"]
    rank = dict(informative_count=16, equivalent_count=0, accuracy=1.0)
    assert gate_report(errors, rank, cfg)["accepted"]
    errors.pop("8")
    assert not gate_report(errors, rank, cfg)["accepted"]


def test_four_terminal_outcomes_use_all_episodes_as_denominator(cfg):
    records = [
        dict(outcome=x, handover=True, max_hold=h, progress=p)
        for x, h, p in (
            ("never_bore", 0, 0),
            ("dropped", 0.5, 0.1),
            ("bore_incomplete", 2, 0.5),
            ("completed", 2, 1),
        )
    ]
    report = summarize(records, cfg)
    assert report["drop_rate"] == 0.25 and sum(report["outcomes"].values()) == 4
    assert report["grasp_2s_rate"] == 0.5 and report["transport_success_rate"] == 0.25


def test_surface_fk_and_patch_distance_have_finite_action_gradients(cfg, surface):
    state = st.initial_state(2)
    state.requires_grad_()
    points, normals = surface(state)
    patches = torch.zeros(2, 18, cfg.patch_samples, 7)
    patches[:, :, :, :3] = points.detach()[:, :, :1] + 0.005 * normals.detach()[:, :, :1]
    patches[:, :, :, 3:6] = -normals.detach()[:, :, :1]
    patches[:, :, :, 6] = 1
    gap, quality = surface.patch_geometry(state, patches, torch.ones(2, 18))
    (gap.sum() + quality.sum()).backward()
    assert state.grad.isfinite().all() and state.grad.abs().sum() > 0


def test_world_fixed_object_and_zero_assistance_targets_are_exact(cfg, surface):
    world = ContactWorld(cfg, surface)
    state = st.initial_state(2)
    task = initial_task(state)
    from test_physics_model import cube_geometry

    context = torch.zeros(2, 20)
    context[:, 0] = 0.15
    context[:, 1:10] = torch.eye(3).flatten() * 0.001
    context[:, 13:15] = 1
    context[:, 17] = -9.81
    context[:, 19] = 0.02
    patches = torch.zeros(2, 18, cfg.patch_samples, 7)
    nxt, info = world.step(
        state,
        torch.zeros(2, 12),
        state[:, 50:63],
        context,
        cube_geometry(2),
        task,
        patches,
        torch.zeros(2, 18),
    )
    torch.testing.assert_close(nxt[:, 37:44], state[:, 37:44])
    assert info["object_fixed"].all() and info["assistance_wrench"].abs().sum() == 0
    assert info["surface_load"].shape == (2, 54)
    assert info["target_surface_load"].sum() == 0


def test_real_fixed_release_dynamic_snapshot_and_constraints(scene, cfg):
    env = TwoStageEnv(scene, cfg, 2, regions=False)
    state = st.initial_state(2)
    state[:, st.OP] = torch.tensor([0.3, 0, 0.15])
    state[:, st.WP] = torch.tensor([-0.25, -0.2, 0.42])
    try:
        env.reset(state)
        env.set_mode(True, state[:, 37:44], 0)
        target = env.state()[:, 50:63]
        for _ in range(8):
            after, info = env.step_targets(target)
        assert (after[:, st.OP] - state[:, st.OP]).abs().max() < 0.001
        fixed = env.snapshot()
        env.set_mode(False, strength=0)
        released, _ = env.step_targets(target)
        assert (released[:, st.OV.start + 2] < 0).all()
        moving = env.snapshot()
        before = env.state()
        env.step_targets(target)
        env.restore(moving)
        torch.testing.assert_close(env.state(), before, atol=1e-6, rtol=1e-6)
        assert not env.fixed.any()
        env.restore(fixed)
        assert env.fixed.all()
    finally:
        env.close()


def test_static_object_cannot_collect_future_segments_or_hold_early(cfg):
    s = st.initial_state(2)
    t = initial_task(s, 1)
    info = evidence()
    t[:, BEARING_RUN] = 0.12
    # Jump through the first segment; remaining credit needs fresh displacement.
    jumped = s.clone()
    jumped[:, st.OP.start] += 0.08
    t, _ = update_task(s, jumped, t, info, LinearPath(), torch.arange(2), cfg)
    assert (t[:, SEGMENT] == 1).all()
    p = t[:, PROGRESS].clone()
    for _ in range(10):
        t, _ = update_task(jumped, jumped, t, info, LinearPath(), torch.arange(2), cfg)
    torch.testing.assert_close(t[:, PROGRESS], p)
    assert (t[:, PROGRESS] < 1).all()


def test_zero_assistance_bearing_certifies_six_and_holds_one_hundred_steps(cfg):
    s = st.initial_state(2)
    t = initial_task(s, 1)
    info = evidence()
    for _ in range(100):
        t, _ = update_task(s, s, t, info, LinearPath(), torch.arange(2), cfg)
    torch.testing.assert_close(t[:, MAX_HOLD], torch.full((2,), 2.0), atol=2e-6, rtol=0)
    assert (t[:, MAX_HOLD] + 1e-6 >= cfg.hold_seconds).all()


def test_replay_never_crosses_terminal_timeout_or_handover():
    replay = WindowReplay(100)
    batch = dict(
        state=torch.arange(12).reshape(6, 2, 1).float(),
        terminated=torch.zeros(6, 2, dtype=torch.bool),
        truncated=torch.zeros(6, 2, dtype=torch.bool),
        handover=torch.zeros(6, 2, dtype=torch.bool),
        regime=torch.zeros(6, 2, dtype=torch.long),
    )
    batch["terminated"][2, 0] = True
    batch["truncated"][2, 1] = True
    replay.add(batch)
    sampled = replay.sample(20, 3, "cpu")
    for j in range(20):
        assert not (
            sampled["terminated"][:-1, j]
            | sampled["truncated"][:-1, j]
            | sampled["handover"][:-1, j]
        ).any()


@pytest.mark.parametrize("stage", ["A", "B"])
def test_real_transition_wm_supervision_and_imagination_backward(scene, cfg, surface, stage):
    from test_physics_model import cube_geometry

    cfg.stage = stage
    env = TwoStageEnv(scene, cfg, 2)
    try:
        s = st.initial_state(2)
        s[:, st.OP] = torch.tensor([0.3, 0, 0.02])
        s[:, st.WP] = torch.tensor([-0.25, -0.2, 0.42])
        env.reset(s)
        env.set_mode(stage == "A", s[:, 37:44], 0)
        task = initial_task(s, int(stage == "B"))
        points, normals = surface(s)
        patches = torch.zeros(2, 18, cfg.patch_samples, 7)
        patches[..., :3] = points[:, :, :1].detach() + normals[:, :, :1].detach() * 0.005
        patches[..., 3:6] = -normals[:, :, :1].detach()
        patches[..., 6] = 1
        confidence = torch.ones(2, 18)
        lib = SimpleNamespace(patches=patches, confidence=confidence, geometry=cube_geometry(1))
        rows = []
        for _ in range(2):
            before = env.state()
            target = before[:, 50:63]
            action = torch.zeros(2, 12)
            after, info = env.step_targets(target, action)
            r = dict(
                state=before,
                next_state=after,
                ids=torch.arange(2),
                context=env.context.clone(),
                action=action,
                targets=target,
                task=task,
                bearing=torch.zeros(2, dtype=torch.bool),
            )
            for k in (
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
                r[k] = info[k].clone()
            rows.append(r)
        batch = {k: torch.stack([r[k] for r in rows]) for k in rows[0]}
        world = ContactWorld(cfg, surface)
        loss = world.loss(batch, lib)
        loss.backward()
        assert torch.isfinite(loss) and all(
            torch.isfinite(p.grad).all() for p in world.parameters() if p.grad is not None
        )
        # An endpoint action has a path through the actual adapter/targets and WM
        # to the geometric task objective. No optimizer is stepped in this test.
        policy = ContactPolicy(cfg)
        # Formal A calibrates this adapter before any actor update. Supply a
        # nonconstant map here without running that fitting procedure.
        with torch.no_grad():
            torch.nn.init.normal_(policy.executor.adapter.net[-1].weight, std=0.001)
        state = env.state()
        history = observation(state, task)[:, None].repeat(1, cfg.history, 1)
        objective = state.new_zeros(())
        # Exercise the complete multi-step task/reward graph, including mutable
        # task counters, without taking an optimizer step or launching training.
        for _ in range(4):
            action, _, _, _ = policy.sample(
                history,
                patches,
                confidence,
                torch.ones(2, 54, dtype=torch.bool),
                torch.zeros(2, 28),
                True,
            )
            memory, target, _ = policy.execute(state, task, action, patches, confidence)
            pred, pi = world.step(
                state, memory, target, env.context, cube_geometry(2), task, patches, confidence
            )
            nt, events = update_task(state, pred, task, pi, LinearPath(), torch.arange(2), cfg)
            reward, _ = transition_reward(
                surface, state, pred, task, nt, pi, events, patches, confidence, cfg, True
            )
            objective = objective + reward.sum()
            if stage == "B":
                # Free-object far snapshots need not yield bearing reward. Probe
                # input gradients through the same geometry as the A objective.
                from handmimic.two_stage.task import potential

                objective = objective + potential(surface, pred, patches, confidence)[0].sum()
            history = torch.cat((history[:, 1:], observation(pred, nt)[:, None]), 1)
            state, task = pred, nt
        grad = torch.autograd.grad(objective, policy.mean.bias)[0]
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    finally:
        env.close()


def test_warp_surface_reader_and_weld_restore_match_native(scene, cfg, surface):
    if not torch.cuda.is_available():
        pytest.skip("physical GPU 1 needed for Warp regression")
    gpu_cfg = deepcopy(cfg)
    gpu_cfg.device, gpu_cfg.backend = "cuda:0", "warp"
    native = TwoStageEnv(scene, cfg, 2)
    warp = TwoStageEnv(scene, gpu_cfg, 2)
    try:
        state = st.initial_state(2)
        state[:, st.OP] = torch.tensor([0.3, 0, 0.15])
        state[:, st.WP] = torch.tensor([-0.25, -0.2, 0.42])
        native.reset(state)
        warp.reset(state.cuda())
        native.set_mode(True, state[:, 37:44], 0)
        warp.set_mode(True, state[:, 37:44].cuda(), 0)
        target = native.state()[:, 50:63]
        for _ in range(3):
            x, ni = native.step_targets(target)
            y, wi = warp.step_targets(target.cuda())
        torch.testing.assert_close(x[:, st.OP], y[:, st.OP].cpu(), atol=5e-4, rtol=2e-3)
        assert wi["surface_substep_load"].shape == (2, cfg.substeps, 54)
        assert wi["target_common_fraction"].sum() == 0
        snapshot = warp.snapshot()
        warp.set_mode(False, strength=0)
        warp.step_targets(target.cuda())
        warp.restore(snapshot)
        assert warp.fixed.all()
        replay, _ = warp.step_targets(target.cuda())
        warp.restore(snapshot)
        repeated, _ = warp.step_targets(target.cuda())
        torch.testing.assert_close(replay, repeated, atol=2e-4, rtol=2e-3)
    finally:
        native.close()
        warp.close()


def test_runner_collects_actual_commands_and_restores_b_history(scene, cfg, surface, monkeypatch):
    from pathlib import Path
    import handmimic.two_stage.runner as runner_module

    bank = st.initial_state(2)
    bank[:, st.OP] = torch.tensor([0.3, 0, 0.02])
    bank[:, st.WP] = torch.tensor([-0.25, -0.2, 0.42])
    bank[:, st.TP] = bank[:, st.WP]
    path = LinearPath()
    lib = SimpleNamespace(
        names=["fixture0", "fixture1"],
        object_dir=Path(scene).parent,
        patches=torch.zeros(2, 18, 4, 7),
        confidence=torch.zeros(2, 18),
        supported_mask=torch.ones(2, 54, dtype=torch.bool),
        seed=torch.zeros(2, 7),
        lengths=path.lengths,
        segment=path.segment,
        future=lambda state, ids, task: torch.zeros(len(state), 28),
    )
    monkeypatch.setattr(runner_module, "reset_banks", lambda *_: (bank[:, None], None, None))
    policy = ContactPolicy(cfg)
    runner = runner_module.TwoStageRunner(cfg, lib, policy, surface)
    try:
        entry, _ = runner.step()
        torch.testing.assert_close(entry["targets"], entry["next_state"][:, 50:63])
        assert entry["surface_load"].shape == (2, 54) and not entry["on_policy"].any()
        # Synthetic pool fixture tests restore mechanics; it makes no claim that
        # this no-contact state is a successful physical handover.
        history = runner.history.clone()
        history[:, 0, 0] = 0.123
        runner.pool.add(
            runner.env,
            torch.arange(2),
            runner.ids,
            runner.frame,
            runner.task,
            history,
            0,
            extra=dict(
                target_evidence=torch.zeros(2, 54),
                handover_relative_speed=torch.zeros(2),
            ),
        )
        pool = runner.pool
    finally:
        runner.close()
    cfg.stage, cfg.full_episode_probability = "B", 0
    monkeypatch.setattr(runner_module.HandoverPool, "load", lambda *_: pool)
    b = runner_module.TwoStageRunner(cfg, lib, policy, surface, stage_a=policy)
    try:
        assert (b.task[:, 0] == 1).all() and not b.env.fixed.any()
        torch.testing.assert_close(b.history[:, 0, 0], torch.full((2,), 0.123))
        torch.testing.assert_close(b.history[:, -1], observation(b.env.state(), b.task))
        entry, _ = b.step()
        assert entry["on_policy"].all() and (entry["assistance_wrench"] == 0).all()
    finally:
        b.close()
