"""Object-only trajectory interpolation and deterministic actor initialization."""

import numpy as np
import torch
from types import SimpleNamespace

from handmimic.data.object_reference import ObjectReferenceLibrary, _aligned_labels, _smooth_reference
from handmimic.config import Config
from handmimic.models import state as st
from handmimic.models.object_policy import ObjectActor
from handmimic.object_task import (
    BEARING,
    DURATION,
    ELAPSED,
    GOAL_DIM,
    HardTaskMonitor,
    LATCH,
    TAU,
    initial_task,
    update_task,
)
from handmimic.schema import OBJECT_REFERENCE_VERSION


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
    task.requires_grad_()
    goals = library.goals(state, ids, task)
    assert goals.shape == (1, 4, GOAL_DIM)
    assert torch.equal(goals[..., 30:], torch.zeros_like(goals[..., 30:]))
    grad = torch.autograd.grad(goals[:, 0, 0].sum(), task)[0]
    assert grad[:, TAU].abs().min() > 0


def test_reference_clock_uses_external_grasp_schedule(tmp_path):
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
    torch.testing.assert_close(task[0, TAU], torch.tensor(0.1), atol=1e-6, rtol=0)


def test_object_actor_starts_with_open_fingers():
    actor = ObjectActor(hidden=32, history=3, future=4)
    history = torch.zeros(2, 3, 114)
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
        labels, object_id=7, dt=0.02, source_start=0, source="synthetic",
        intent_anchor=np.zeros((3, 5, 3), np.float32),
        intent_confidence=np.ones((3, 5), np.float32),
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
    assert reference["task_start_index"] == 9
    np.testing.assert_allclose(reference["reference_position"][-1], [0, 0, 0.06], atol=1e-6)
    assert np.isfinite(reference["reference_quaternion"]).all()


def test_affordance_aligns_to_source_time_without_robot_approach_poses(tmp_path):
    source = tmp_path / "legacy.npz"
    anchors = np.zeros((4, 5, 3), np.float32)
    anchors[:, :, 0] = np.arange(4)[:, None] * 0.01
    confidence = np.ones((4, 5), np.float32)
    np.savez_compressed(
        source,
        object_id=np.int32(1),
        dt=np.float32(0.02),
        source_start=np.int32(100),
        source=np.asarray("synthetic/clip"),
        intent_anchor=anchors,
        intent_confidence=confidence,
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
    assert result["affordance_valid"].all()
    assert result["affordance"].shape == (5, 64)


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


def test_evaluation_clock_uses_same_external_schedule_after_snapshot():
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
    torch.testing.assert_close(monitor.alignment, torch.tensor([0.5, 0.5]))

    monitor.reset(torch.tensor([0]), torch.tensor([1]), st.initial_state(1))
    torch.testing.assert_close(monitor.alignment[0], torch.tensor(0.5))
