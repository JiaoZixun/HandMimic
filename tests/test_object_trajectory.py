"""Object-only trajectory interpolation and deterministic actor initialization."""

import numpy as np
import pytest
import torch
from types import SimpleNamespace

from handmimic.data.object_reference import ObjectReferenceLibrary, _aligned_labels, _smooth_reference
from handmimic.config import Config
from handmimic.models import state as st
from handmimic.models.object_policy import ObjectActor
from handmimic.models.endpoint_policy import (
    ENDPOINT_DIM,
    ENDPOINT_GOAL_DIM,
    EndpointActor,
    InspireQposAdapter,
)
from handmimic.endpoint_task import (
    EndpointRewards, endpoint_features, initial_endpoint_task, update_endpoint_task,
)
from handmimic.object_task import (
    ELAPSED,
    GOAL_DIM,
    FEATURE_DIM,
    LOSS_TIME,
    task_timeouts,
    HardTaskMonitor,
    LATCH,
    MARKS,
    TAU,
    initial_task,
    update_task,
)
from handmimic.schema import OBJECT_REFERENCE_VERSION
from handmimic.data.contact_intent import INTENT_VERSION, intersect_contact_regions


def _reference_cache(root, count=20, dt=0.02, object_id=1):
    object_dir = root / "objects" / str(object_id)
    train_dir = root / "train"
    object_dir.mkdir(parents=True)
    train_dir.mkdir()
    np.save(object_dir / "points.npy", np.zeros((64, 3), np.float32))
    np.save(object_dir / "normals.npy", np.tile([0, 0, 1], (64, 1)).astype(np.float32))

    time = np.arange(count, dtype=np.float32) * dt
    position = np.zeros((count, 3), np.float32)
    position[:, 0] = 0.1 * time
    angle = 0.4 * time
    quaternion = np.stack(
        (np.cos(angle / 2), np.zeros(count), np.zeros(count), np.sin(angle / 2)), -1
    ).astype(np.float32)
    np.savez_compressed(
        train_dir / "clip.npz",
        version=np.int32(OBJECT_REFERENCE_VERSION),
        object_id=np.int32(object_id),
        dt=np.float32(dt),
        rest_transform=np.eye(4, dtype=np.float32),
        reference_time=time,
        reference_position=position,
        reference_quaternion=quaternion,
        landmarks=np.array([0, 5, 10, 15, count - 1], np.int32),
        source_id=np.array("synthetic/clip"),
    )


def test_object_reference_is_continuous_at_keyframes_and_goal_is_differentiable(tmp_path):
    _reference_cache(tmp_path)
    library = ObjectReferenceLibrary(tmp_path, device="cpu", dt=0.02)
    ids = torch.tensor([0])

    sampled = []
    for time in (0.1 - 1e-5, 0.1 + 1e-5):
        query = torch.tensor([time], requires_grad=True)
        result = library.at(ids, query)
        sampled.append(result)
        assert torch.isfinite(result["angular_velocity"]).all()
    torch.testing.assert_close(
        sampled[0]["linear_velocity"], sampled[1]["linear_velocity"], atol=2e-4, rtol=2e-3
    )
    torch.testing.assert_close(
        sampled[0]["angular_velocity"], sampled[1]["angular_velocity"], atol=2e-4, rtol=2e-3
    )

    state = st.initial_state(1)
    task = initial_task(state)
    task[:, TAU] = 0.07
    task[:, LATCH] = 1
    task.requires_grad_()
    goals = library.goals(state, ids, task)
    assert goals.shape == (1, 4, GOAL_DIM)
    assert torch.equal(goals[..., 30:], torch.zeros_like(goals[..., 30:]))
    grad = torch.autograd.grad(goals[:, 0, 0].sum(), task)[0]
    assert grad[:, TAU].abs().min() > 0


def test_clock_waits_for_bearing_then_advances_at_fixed_rate(tmp_path):
    _reference_cache(tmp_path)
    library = ObjectReferenceLibrary(tmp_path, device="cpu", dt=0.02)
    state = st.initial_state(2)
    ids = torch.tensor([0, 0])
    task = initial_task(state)

    for _ in range(25):
        task = update_task(state, task, torch.zeros(2), library, ids, dt=0.02)
    torch.testing.assert_close(task[0, ELAPSED], torch.tensor(0.5), atol=1e-6, rtol=0)
    torch.testing.assert_close(task[0, TAU], torch.tensor(0.0), atol=1e-6, rtol=0)
    assert task[0, LATCH].item() == 0

    for _ in range(5):
        task = update_task(state, task, torch.zeros(2), library, ids, dt=0.02)
    assert task[0, LATCH].item() == 0
    assert task[0, TAU] == 0
    task = update_task(state, task, torch.tensor([1.0, 0.0]), library, ids, dt=0.02)
    assert task[0, LATCH] == 1 and task[1, LATCH] == 0
    for _ in range(4):
        task = update_task(state, task, torch.zeros(2), library, ids, dt=0.02)
    torch.testing.assert_close(task[0, TAU], torch.tensor(0.1), atol=1e-6, rtol=0)
    assert task[1, TAU] == 0
    assert task[0, LOSS_TIME] > 0
    cfg = Config(task="object_trajectory", future_frames=4, grasp_timeout=0.5, bearing_loss_timeout=0.06)
    assert task_timeouts(task, cfg).all()


def test_object_actor_starts_with_open_fingers():
    actor = ObjectActor(hidden=32, history=3, future=4)
    history = torch.zeros(2, 3, FEATURE_DIM)
    goals = torch.zeros(2, 4, GOAL_DIM)
    geometry = torch.zeros(2, st.GEOMETRY_DIM)

    action = actor(history, goals, geometry)

    assert torch.equal(action[:, :6], torch.zeros(2, 6))
    assert (action[:, 6:] < -0.94).all()


def test_reference_uses_configured_object_geometry_and_labels(tmp_path):
    _reference_cache(tmp_path, object_id=7)
    Config(task="object_trajectory", object_id=7, future_frames=4).validate()
    library = ObjectReferenceLibrary(tmp_path, object_id=7)
    assert library.object_id == 7
    assert library.object_dir == tmp_path / "objects" / "7"
    assert library.clips[0]["object_id"] == 7
    labels = tmp_path / "labels.npz"
    np.savez_compressed(
        labels, object_id=7, source="synthetic", source_time=np.arange(3) * 0.02,
        region=np.zeros((3, 5, 3), np.float32), radius=np.full((3, 5), 0.025),
        confidence=np.ones((3, 5), np.float32),
        minimum_distance=np.full(3, 0.01, np.float32),
    )
    aligned = _aligned_labels(
        dict(object_id=7, source_frame=np.arange(3), source_time=np.arange(3) / 30),
        dict(reference_time=np.array([0, 0.04]), t_task_start=0, time_scale=1),
        np.zeros((64, 3)), labels, 0.02, 0,
    )
    assert aligned["affordance_valid"].all()


def test_short_lift_tail_keeps_complete_observed_object_motion():
    transforms = np.tile(np.eye(4), (12, 1, 1))
    transforms[6:, 2, 3] = np.arange(1, 7) * 0.01
    raw = dict(raw_T_obj=transforms, source_time=np.arange(12) / 30)
    reference = _smooth_reference(
        raw, np.zeros((1, 3)), 0.02, 0.012, 1, 0.5, 3,
    )
    assert reference["task_start_index"] == 5
    np.testing.assert_allclose(reference["reference_position"][0], [0, 0, 0])
    np.testing.assert_allclose(reference["reference_position"][-1], [0, 0, 0.06], atol=1e-6)
    assert np.isfinite(reference["reference_quaternion"]).all()


def test_affordance_aligns_to_source_time_without_robot_approach_poses(tmp_path):
    source = tmp_path / "regions.npz"
    anchors = np.zeros((4, 5, 3), np.float32)
    anchors[:, :, 0] = np.arange(4)[:, None] * 0.01
    confidence = np.ones((4, 5), np.float32)
    np.savez_compressed(
        source,
        object_id=np.int32(1),
        source_time=np.arange(4, dtype=np.float32) * 0.02,
        radius=np.full((4, 5), 0.025, np.float32),
        source=np.asarray("synthetic/clip"),
        region=anchors,
        confidence=confidence,
        minimum_distance=np.array([0.04, 0.01, 0.015, 0.08], np.float32),
    )
    raw = dict(
        source_time=np.arange(5, dtype=np.float32) / 30,
        source_frame=np.arange(100, 105, dtype=np.int32),
    )
    reference = dict(
        reference_time=np.array([0, 0.04], np.float32),
        t_task_start=0.04,
        time_scale=1.0,
    )
    result = _aligned_labels(
        raw, reference, np.zeros((64, 3), np.float32), source, 0.02, 0.04
    )

    assert "approach_position" not in result
    assert "approach_quaternion" not in result
    np.testing.assert_allclose(result["affordance_anchor"][0, :, 0], 0.0, atol=1e-6)
    np.testing.assert_allclose(result["affordance_anchor"][2, :, 0], 0.02, atol=1e-6)
    assert result["affordance_valid"][:4].all()
    assert not result["affordance_valid"][-1]
    assert result["affordance"].shape == (5, 64)
    assert result["hoi_contact"].tolist() == [False, True, True, False, False]


def test_missing_contact_intent_cache_disables_only_the_affordance_prior(tmp_path):
    raw = dict(
        source_time=np.arange(5, dtype=np.float32) / 30,
        source_frame=np.arange(100, 105, dtype=np.int32),
    )
    reference = dict(
        reference_time=np.array([0, 0.04], np.float32),
        t_task_start=0.04,
        time_scale=1.0,
    )

    labels = _aligned_labels(
        raw,
        reference,
        np.zeros((64, 3), np.float32),
        tmp_path / "missing.npz",
        0.02,
        0.5,
    )
    assert labels["affordance"].shape == (28, 64)
    assert not labels["affordance_valid"].any()
    assert not labels["affordance_confidence"].any()
    assert not labels["hoi_contact"].any()


def test_fixed_endpoint_intersection_is_clock_invariant(tmp_path):
    _reference_cache(tmp_path, count=20)
    path = tmp_path / "train" / "clip.npz"
    with np.load(path, allow_pickle=False) as data:
        saved = {name: data[name] for name in data.files}
    anchors = np.zeros((20, 5, 3), np.float32)
    anchors[..., 0] = np.arange(20, dtype=np.float32)[:, None] * 0.001
    confidence = np.zeros((20, 5), np.float32)
    confidence[2, 0], confidence[2, 1] = 0.65, 0.75
    confidence[7, 0], confidence[7, 3] = 0.90, 0.95
    hoi_contact = np.zeros(20, np.bool_)
    hoi_contact[2] = True
    saved.update(
        affordance=np.zeros((20, 64), np.float32),
        affordance_valid=confidence.max(-1) > 0,
        affordance_anchor=anchors,
        affordance_radius=np.full((20, 5), 0.02, np.float32),
        affordance_confidence=confidence,
        hoi_contact=hoi_contact,
        affordance_time=np.arange(20, dtype=np.float32) * 0.02,
        label_source=np.asarray("synthetic"),
        label_sha256=np.asarray("synthetic-hash"),
        fixed_intent_version=np.int32(INTENT_VERSION),
        fixed_intent_anchor=anchors[2],
        fixed_intent_normal=np.tile([0, 0, 1], (5, 1)).astype(np.float32),
        fixed_intent_radius=np.full(5, 0.002, np.float32),
        fixed_intent_confidence=confidence[2],
        fixed_intent_source_time=np.array([0.04, 0.08], np.float64),
        fixed_intent_source_frames=np.array([1, 2], np.int32),
        fixed_intent_constraint_count=np.full(5, 3, np.int32),
        fixed_intent_surface_count=np.full(5, 8, np.int32),
        fixed_intent_valid=np.bool_(True),
    )
    np.savez_compressed(path, **saved)

    library = ObjectReferenceLibrary(tmp_path, device="cpu", dt=0.02, require_fixed_intent=True)
    assert library.fixed_intent_source_frames.tolist() == [[1, 2]]
    state = st.initial_state(1)
    task_a = initial_task(state)
    task_b = task_a.clone()
    task_a[:, TAU] = 0.02
    task_b[:, TAU] = 0.24
    goals_a = library.endpoint_goals(state, torch.tensor([0]), task_a)
    goals_b = library.endpoint_goals(state, torch.tensor([0]), task_b)
    assert goals_a.shape == (1, 4, ENDPOINT_GOAL_DIM)
    torch.testing.assert_close(goals_a[..., 15:], goals_b[..., 15:])
    assert torch.equal(goals_a[:, :, 15], torch.full((1, 4), 0.002))


def test_contact_intersection_excludes_union_and_approach_frames():
    transforms = np.tile(np.eye(4), (8, 1, 1))
    transforms[5:, 0, 3] = 0.02
    distance = np.full((8, 5), 0.1, np.float32)
    distance[2:, :2] = 0.01
    confidence = np.zeros((8, 5), np.float32)
    confidence[2:, :2] = 0.9
    centers = np.zeros((8, 5, 3), np.float32)
    centers[:2, :, 0] = -1  # Noncontact approach regions must not constrain the result.
    centers[4:, :2, 0] = 0.01
    radius = np.full((8, 5), 0.012, np.float32)
    surface = np.array([[-0.01, 0, 0], [0.005, 0, 0], [0.02, 0, 0]], np.float32)
    intent = intersect_contact_regions(
        transforms, centers, radius, confidence, distance, surface,
        np.tile([0, 0, 1], (3, 1)), np.arange(8) / 30,
    )
    assert intent["fixed_intent_valid"]
    assert intent["fixed_intent_interval"].tolist() == [2, 8]
    assert intent["fixed_intent_surface_count"].tolist() == [1, 1, 0, 0, 0]
    np.testing.assert_allclose(intent["fixed_intent_anchor"][:2, 0], 0.005)
    # Every point in the returned conservative ball stays inside all source patches.
    assert np.all(intent["fixed_intent_radius"][:2] <= 0.00701)
    centers[4:, 0, 0] = 0.08
    invalid = intersect_contact_regions(
        transforms, centers, radius, confidence, distance, surface,
        np.tile([0, 0, 1], (3, 1)), np.arange(8) / 30,
    )
    assert invalid["fixed_intent_valid"]  # Single-finger intent remains a valid task condition.
    assert invalid["fixed_intent_confidence"][0] == 0


def test_endpoint_policy_and_inspire_adapter_have_finite_bounded_targets():
    state = st.initial_state(2)
    state[:, 0] = torch.tensor([0.1, -0.1])
    history = endpoint_features(state, initial_task(state))[:, None].expand(-1, 3, -1).contiguous()
    goals = torch.zeros(2, 4, ENDPOINT_GOAL_DIM)
    goals[:, :, 15:30] = 0.02
    goals[:, :, 30:35] = 0.02
    goals[:, :, 35:40] = torch.tensor([1.0, 1.0, 0.7, 0.2, 0.1])
    geometry = torch.zeros(2, st.GEOMETRY_DIM)
    actor = EndpointActor(hidden=32, history=3, future=4)
    endpoint = actor(history, goals, geometry)
    assert endpoint.shape == (2, ENDPOINT_DIM)
    assert torch.isfinite(endpoint).all()

    adapter = InspireQposAdapter(hidden=32)
    with torch.no_grad():
        adapter.net[-1].weight.normal_(std=0.01)
    endpoint.retain_grad()
    targets = adapter(state, endpoint)
    assert targets.shape == (2, 13)
    assert torch.isfinite(targets).all()
    assert torch.all(targets[:, 3:7].norm(dim=-1) > 0.99)
    assert (targets[:, 7:] >= 0).all() and (targets[:, 7:] <= torch.tensor([1.308, 0.5997, 1.47, 1.47, 1.47, 1.47])).all()
    targets.square().sum().backward()
    assert endpoint.grad is not None and torch.isfinite(endpoint.grad).all()


def test_endpoint_intent_match_is_fixed_and_palm_probes_do_not_replace_finger_regions():
    reward = EndpointRewards.__new__(EndpointRewards)
    reward.library = SimpleNamespace(
        fixed_intent_anchor=torch.zeros(1, 5, 3),
        fixed_intent_normal=torch.tensor([[[1.0, 0.0, 0.0]] * 5]),
        fixed_intent_radius=torch.full((1, 5), 0.02),
        fixed_intent_confidence=torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0]]),
    )
    state = st.initial_state(1)
    ids = torch.tensor([0])
    local = {"points": torch.zeros(1, 16, 3)}
    score_a, valid_a = reward.affordance_match(state, torch.zeros(1, 26), ids, None, local)
    task_later = torch.zeros(1, 26)
    task_later[:, TAU] = 0.5
    score_b, valid_b = reward.affordance_match(state, task_later, ids, None, local)
    torch.testing.assert_close(score_a, torch.ones_like(score_a))
    torch.testing.assert_close(score_a, score_b)
    assert valid_a.item() == valid_b.item() == 1


def test_endpoint_path_progress_requires_ordered_object_motion(tmp_path):
    _reference_cache(tmp_path, count=20)
    library = ObjectReferenceLibrary(tmp_path, device="cpu", dt=0.02)
    state = st.initial_state(1)
    ids = torch.tensor([0])
    task = initial_endpoint_task(state)
    bearing = torch.ones(1)

    for _ in range(8):
        task = update_endpoint_task(state, task, bearing, library, ids, 0.02)
    assert task[0, MARKS][0] == 1
    assert task[0, MARKS][1:].sum() == 0

    state = state.clone()
    state[:, st.OP.start] = 0.005
    from handmimic.rotations import exp
    state[:, st.OQ] = exp(torch.tensor([[0.0, 0.0, 0.02]]))
    task = update_endpoint_task(state, task, bearing, library, ids, 0.02)
    assert 0 < float(task[0, MARKS][1]) < 1
    progress = task[0, MARKS][1].clone()
    for _ in range(8):
        task = update_endpoint_task(state, task, bearing, library, ids, 0.02)
    torch.testing.assert_close(task[0, MARKS][1], progress)
    assert task[0, MARKS][2:].sum() == 0


def test_endpoint_path_cannot_skip_to_end_then_collect_marks_by_waiting(tmp_path):
    _reference_cache(tmp_path)
    library = ObjectReferenceLibrary(tmp_path)
    state = st.initial_state(1)
    task = initial_endpoint_task(state)
    ids, bearing = torch.tensor([0]), torch.ones(1)
    for _ in range(8):
        task = update_endpoint_task(state, task, bearing, library, ids)
    end = library.at(ids, torch.tensor([0.38]))
    state[:, st.OP] = task[:, :3] + end["position"]
    state[:, st.OQ] = end["quaternion"]
    task = update_endpoint_task(state, task, bearing, library, ids)
    marks_after_jump = task[:, MARKS].clone()
    for _ in range(30):
        task = update_endpoint_task(state, task, bearing, library, ids)
    torch.testing.assert_close(task[:, MARKS], marks_after_jump)
    assert task[:, MARKS].sum() < library.landmark_valid.sum()


@pytest.mark.parametrize("motion", ["combined", "rotation", "hold"])
def test_endpoint_path_accepts_ordered_motion_and_static_hold(tmp_path, motion):
    _reference_cache(tmp_path)
    path = tmp_path / "train" / "clip.npz"
    with np.load(path) as data:
        saved = {name: data[name] for name in data.files}
    if motion in ("rotation", "hold"):
        saved["reference_position"][:] = 0
    if motion == "hold":
        saved["reference_quaternion"][:] = [1, 0, 0, 0]
    np.savez_compressed(path, **saved)
    library = ObjectReferenceLibrary(tmp_path)
    state = st.initial_state(1)
    origin = state[:, st.OP].clone()
    task = initial_endpoint_task(state)
    ids, bearing = torch.tensor([0]), torch.ones(1)
    for _ in range(8):
        task = update_endpoint_task(state, task, bearing, library, ids)
    assert task[:, MARKS].sum() < library.landmark_valid.sum()
    for frame in range(1, 20):
        state[:, st.OP] = origin + library.positions[:, frame]
        state[:, st.OQ] = library.quaternions[:, frame]
        task = update_endpoint_task(state, task, bearing, library, ids)
    # A stationary reference segment needs its full measured dwell duration.
    for _ in range(30 if motion == "hold" else 0):
        task = update_endpoint_task(state, task, bearing, library, ids)
    torch.testing.assert_close(task[:, MARKS], library.landmark_valid)


def test_evaluation_clock_has_no_fixed_grasp_alignment():
    ids = torch.tensor([0, 1])
    library = SimpleNamespace(grasp_buffer_seconds=0.5)
    cfg = SimpleNamespace(grasp_buffer_seconds=0.5)
    monitor = HardTaskMonitor(
        2,
        "cpu",
        cfg,
        library,
        ids,
        st.initial_state(2),
    )
    torch.testing.assert_close(monitor.alignment, torch.zeros(2))

    monitor.reset(torch.tensor([0]), torch.tensor([1]), st.initial_state(1))
    assert monitor.alignment[0] == 0


def test_physical_clock_and_monitor_survive_late_snapshot_restore(tmp_path):
    _reference_cache(tmp_path, count=60)
    lib = ObjectReferenceLibrary(tmp_path)
    cfg = Config(task="object_trajectory", future_frames=4)
    ids = torch.tensor([0])
    state = st.initial_state(1)
    monitor = HardTaskMonitor(1, "cpu", cfg, lib, ids.clone(), state)
    task = initial_task(state)
    info = dict(normal_load=torch.tensor([[0.2, 0.2, 0, 0, 0, 0, 0.0]]),
                impulse=torch.zeros(1, 7, 3), slip=torch.zeros(1, 7),
                opposed=torch.ones(1), clearance=torch.full((1,), 0.02), weight=torch.ones(1), dt=cfg.dt)
    info["impulse"][0, 0, 2] = 0.02
    for _ in range(5):
        task = update_task(state, task, torch.ones(1), lib, ids, cfg.dt)
        monitor.update(state, info, task[:, ELAPSED])
    torch.testing.assert_close(monitor.task, task)
    saved = monitor.snapshot(ids)
    monitor.reset(ids, ids.clone(), state)
    monitor.restore(saved, ids)
    monitor.update(state, info, task[:, ELAPSED] + cfg.dt)
    torch.testing.assert_close(monitor.clock, torch.tensor([0.12]))
    assert monitor.path_samples == 6
