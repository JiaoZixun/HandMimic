"""Approach bias, unified execution limits, intent-edge reward and progress accounting."""

import math
from types import SimpleNamespace

import torch

from handmimic.config import Config
from handmimic.endpoint_task import (
    EndpointRewards, MARKS, initial_endpoint_task, update_endpoint_task, DURATION,
)
from handmimic.models import state as st
from handmimic.models.endpoint_policy import (
    APPROACH_STANDOFF, ENDPOINT_GOAL_DIM, EndpointActor, approach_gate, limit_targets,
)


def _goals(anchor, normal, radius=0.01, confidence=(0.0, 1.0, 0.0, 0.0, 0.0)):
    g = torch.zeros(1, 4, ENDPOINT_GOAL_DIM)
    g[..., 15:30] = torch.tensor(anchor).repeat(5)
    g[..., 30:45] = torch.tensor(normal).repeat(5)
    g[..., 45:50] = radius
    g[..., 50:55] = torch.tensor(confidence)
    return g


def _history(tips, palm=(0.3, 0.0, 0.0)):
    h = torch.zeros(1, 3, 55)
    h[..., :15] = torch.tensor(tips).repeat(5)
    h[..., 15:18] = torch.tensor(palm)
    h[..., 18:24] = torch.tensor([1.0, 0, 0, 0, 1.0, 0])
    return h


def test_far_hand_targets_standoff_not_object_surface():
    actor = EndpointActor(hidden=16)
    goals = _goals((0.05, 0, 0), (1.0, 0, 0))
    far = _history((0.30, 0.0, 0.0))
    tips, _, near, _ = actor.nominal(far, goals)
    assert near.item() == 0
    # Step is bounded and does not jump onto the anchor from 25 cm away.
    assert (tips[0, 1] - far[0, -1, 3:6]).norm() <= 0.03 + 1e-6
    # Outside the transition band the target is the standoff pose, not the surface.
    state = _history((0.14, 0.0, 0.0))
    tips, _, near, _ = actor.nominal(state, goals)
    assert near.item() == 0
    assert tips[0, 1, 0] >= 0.05 + APPROACH_STANDOFF - 1e-6
    # Inside the band the standoff is released continuously: targets move inward
    # monotonically and never overshoot the anchor.
    previous = 1.0
    for x in (0.10, 0.09, 0.08, 0.07, 0.065, 0.06):
        tips, _, _, _ = actor.nominal(_history((x, 0.0, 0.0)), goals)
        assert 0.05 - 1e-6 <= tips[0, 1, 0].item() <= x + 1e-6
        assert tips[0, 1, 0].item() <= previous + 1e-6
        previous = tips[0, 1, 0].item()


def test_near_gate_removes_standoff_so_contact_is_possible():
    actor = EndpointActor(hidden=16)
    goals = _goals((0.05, 0, 0), (1.0, 0, 0))
    inside = _history((0.055, 0.0, 0.0))
    tips, _, near, _ = actor.nominal(inside, goals)
    assert near.item() > 0.99
    assert abs(tips[0, 1, 0].item() - 0.05) < 1e-4


def test_execution_limiter_bounds_wrist_speed_and_slows_near_contact():
    state = st.initial_state(2)
    targets = torch.cat((state[:, st.TP] + torch.tensor([0.5, 0, 0]), state[:, st.TQ],
                         state[:, st.TJ] + 1.0), -1)
    out = limit_targets(state, targets, torch.tensor([0.0, 1.0]))
    step = (out[:, :3] - state[:, st.TP]).norm(dim=-1)
    assert step[0] <= 0.010 + 1e-6 and step[1] <= 0.003 + 1e-6 and step[1] < step[0]
    assert (out[:, 7:] - state[:, st.TJ]).abs().max() <= 0.06 + 1e-6


def _reward():
    reward = EndpointRewards.__new__(EndpointRewards)
    reward.cfg = Config(task="endpoint_trajectory", future_frames=4)
    reward.library = SimpleNamespace(
        landmark_valid=torch.ones(1, 12),
        fixed_intent_anchor=torch.tensor([[[0.05, 0.0, 0.0]] * 5]),
        fixed_intent_normal=torch.tensor([[[1.0, 0.0, 0.0]] * 5]),
        fixed_intent_radius=torch.full((1, 5), 0.01),
        fixed_intent_confidence=torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0]]),
        reference=lambda ids, task, offset=0: dict(position=torch.zeros(1, 3),
                                                   quaternion=torch.tensor([[1.0, 0, 0, 0]])),
    )
    return reward


def _local(x):
    points = torch.zeros(1, 16, 3)
    points[:, :5, 0] = x
    return dict(points=points, distance=torch.full((1, 16), 0.1), normal=torch.zeros(1, 16, 3))


def test_reach_is_monotone_with_far_field_gradient():
    reward, state = _reward(), st.initial_state(1)
    ids = torch.tensor([0])
    scores = [reward.reach(state, None, _local(x), ids)[0].item() for x in (0.5, 0.3, 0.15, 0.07)]
    assert all(b > a for a, b in zip(scores, scores[1:]))
    # Far-field increment is not vanishing (near-linear kernel).
    assert scores[1] - scores[0] > 0.2 * (scores[3] - scores[2])


def _info(load_finger=0.0, speed=0.0, palm=0.0):
    info = dict(weight=torch.ones(1), normal_load=torch.zeros(1, 7), impulse=torch.zeros(1, 7, 3),
                slip=torch.zeros(1, 7), opposed=torch.zeros(1), clearance=torch.zeros(1),
                penetration=torch.zeros(1), normal_speed=torch.zeros(1, 7), dt=0.02)
    info["normal_load"][:, 1] = load_finger
    info["normal_load"][:, 5] = palm
    info["normal_speed"][:, 1] = speed
    info["normal_load"][:, 6] = 1.0
    info["impulse"][:, 6, 2] = 0.02
    return info


def test_no_standing_reward_for_pressing_and_off_intent_contact_costs():
    reward, state = _reward(), st.initial_state(1)
    task, ids = initial_endpoint_task(state), torch.tensor([0])
    action = torch.zeros(1, 12)
    free = reward.cost(state, state, action, task, ids, None, _info(), _local(0.06))[0]
    pressing = reward.cost(state, state, action, task, ids, None, _info(1.0), _local(0.06))[0]
    # Without a time-gated load cost, a free hand is not penalised for not pushing.
    assert free <= pressing + 1e-9
    off = reward.cost(state, state, action, task, ids, None, _info(1.0), _local(0.12))[0]
    assert off > pressing
    impact = reward.cost(state, state, action, task, ids, None, _info(1.0, speed=0.8), _local(0.06))[0]
    assert impact > pressing


def _library(points):
    n = len(points)
    position = torch.tensor(points)
    marks = torch.cat((position[1:], position[-1:].expand(13 - n, 3)))[None]
    valid = torch.zeros(1, 12)
    valid[:, : n - 1] = 1
    return SimpleNamespace(
        lengths=torch.tensor([n]), dt=0.02,
        landmarks=lambda ids, task: dict(
            position=marks, quaternion=torch.tensor([[1.0, 0, 0, 0]]).expand(1, 12, 4),
            time=torch.arange(1, 13, dtype=torch.float32)[None] * 0.02, valid=valid),
        reference=lambda ids, task, offset=0: dict(position=position[None, -1],
                                                   quaternion=torch.tensor([[1.0, 0, 0, 0]])),
    )


def test_soft_evidence_window_reaches_certification_unlike_old_recursion():
    state = st.initial_state(1)
    task = initial_endpoint_task(state)
    lib = _library([[0, 0, 0], [0, 0, 0.05]])
    for _ in range(40):
        task = update_endpoint_task(state, task, torch.tensor([0.8]), lib, torch.tensor([0]))
    assert task[0, DURATION] > 0.75
    assert task[0, 9] > 0.5  # latch


def test_prelatch_lift_displacement_is_credited_on_first_segment():
    state = st.initial_state(1)
    task = initial_endpoint_task(state)
    lib = _library([[0, 0, 0], [0, 0, 0.05], [0, 0, 0.10]])
    moved = state.clone()
    moved[:, st.OP.start + 2] = 0.02
    task = update_endpoint_task(moved, task, torch.tensor([1.0]), lib, torch.tensor([0]))
    assert math.isclose(task[0, MARKS][0].item(), 0.4, abs_tol=1e-4)
    # Static object cannot re-earn progress.
    again = update_endpoint_task(moved, task, torch.tensor([1.0]), lib, torch.tensor([0]))
    assert torch.allclose(again[0, MARKS], task[0, MARKS])
    assert approach_gate is not None


def test_reference_weight_is_zero_inside_contact_band_and_one_far_away():
    from handmimic.models.endpoint_policy import NEAR_INNER, NEAR_OUTER, reference_guidance
    edge = torch.tensor([0.0, NEAR_INNER, (NEAR_INNER + NEAR_OUTER) / 2, NEAR_OUTER, 0.3])
    weight = reference_guidance(edge)
    assert weight[0] == 0 and weight[1] == 0
    assert 0 < weight[2] < 1
    assert weight[3] == 1 and weight[4] == 1
    assert torch.all(weight[1:] >= weight[:-1])


def test_reach_potential_spends_most_of_its_range_on_the_approach():
    reward, state = _reward(), st.initial_state(1)
    ids = torch.tensor([0])
    start = reward.reach(state, None, _local(0.50), ids)[0].item()
    band = reward.reach(state, None, _local(0.07), ids)[0].item()
    far = reward.reach(state, None, _local(1.50), ids)[0].item()
    assert band - start > 0.5
    assert far > 0 and start > far
