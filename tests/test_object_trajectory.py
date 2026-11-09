"""Object-only trajectory interpolation and deterministic actor initialization."""

import numpy as np
import torch

from handmimic.data.object_reference import ObjectReferenceLibrary
from handmimic.models import state as st
from handmimic.models.object_policy import ObjectActor
from handmimic.object_task import (
    BEARING,
    DURATION,
    ELAPSED,
    LATCH,
    TAU,
    initial_task,
    update_task,
)
from handmimic.schema import OBJECT_REFERENCE_VERSION


def _reference_cache(root, count=20, dt=0.02):
    object_dir = root / "objects" / "1"
    train_dir = root / "train"
    object_dir.mkdir(parents=True)
    train_dir.mkdir()
    np.save(object_dir / "points.npy", np.zeros((64, 3), np.float32))
    np.save(object_dir / "normals.npy", np.tile([0, 0, 1], (64, 1)).astype(np.float32))
    np.save(object_dir / "reach_candidates.npy", np.zeros((16, 3), np.float32))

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
        object_id=np.int32(1),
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
    assert goals.shape == (1, 4, 15)
    grad = torch.autograd.grad(goals[:, 0, 0].sum(), task)[0]
    assert grad[:, TAU].abs().min() > 0


def test_object_task_clock_requires_continuous_bearing(tmp_path):
    _reference_cache(tmp_path)
    library = ObjectReferenceLibrary(tmp_path, device="cpu", dt=0.02)
    state = st.initial_state(1)
    ids = torch.tensor([0])
    task = initial_task(state)

    for _ in range(10):
        task = update_task(state, task, torch.zeros(1), library, ids, dt=0.02)
    torch.testing.assert_close(task[0, ELAPSED], torch.tensor(0.2), atol=1e-6, rtol=0)
    assert task[0, TAU].item() == 0
    assert task[0, LATCH].item() == 0

    for _ in range(20):
        task = update_task(state, task, torch.ones(1), library, ids, dt=0.02)
    assert task[0, DURATION].item() >= 0.39
    assert task[0, LATCH].item() > 0.99
    assert task[0, BEARING].item() == 1
    assert task[0, TAU].item() > 0.25


def test_object_actor_starts_with_open_fingers():
    actor = ObjectActor(hidden=32, history=3, future=4)
    history = torch.zeros(2, 3, 114)
    goals = torch.zeros(2, 4, 15)
    geometry = torch.zeros(2, st.GEOMETRY_DIM)

    action = actor(history, goals, geometry)

    assert torch.equal(action[:, :6], torch.zeros(2, 6))
    assert (action[:, 6:] < -0.94).all()
