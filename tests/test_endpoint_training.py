"""Endpoint/adapter/WM gradient and contact-topology regression checks."""

import pytest
import torch

from handmimic.config import Config
from handmimic.endpoint_task import EndpointRewards, endpoint_features, initial_endpoint_task
from handmimic.models import state as st
from handmimic.models.endpoint_policy import (
    ENDPOINT_GOAL_DIM,
    EndpointPolicy,
    _quaternion_from_matrix,
    _rotation_from_6d,
    endpoint_observation,
)
from handmimic.models.world_model import WorldModel
from handmimic.rotations import exp, matrix, log
from handmimic.schema import (
    check_endpoint_checkpoint,
    endpoint_metadata,
    ENDPOINT_CHECKPOINT_VERSION,
)
from handmimic.starts import bearing_certificate
from types import SimpleNamespace


@pytest.mark.parametrize("vector", [(0.0, 0.0, 0.0), (0.0, 3.14159265, 0.0), (0.7, -0.3, 0.4)])
def test_adapter_rotation_roundtrip_and_nonzero_identity_gradient(vector):
    value = torch.tensor([vector], requires_grad=True)
    q = _quaternion_from_matrix(matrix(exp(value)))
    torch.testing.assert_close(matrix(q), matrix(exp(value)), atol=1e-6, rtol=1e-5)
    gradient = torch.autograd.grad(log(q).sum(), value)[0]
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0.1


def test_adapter_handles_degenerate_rotation_columns():
    value = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]])
    rotation = _rotation_from_6d(value)
    torch.testing.assert_close(
        rotation.transpose(-1, -2) @ rotation, torch.eye(3).expand(2, -1, -1)
    )
    torch.testing.assert_close(torch.det(rotation), torch.ones(2))


def test_endpoint_gradients_pass_through_explicit_pd_targets_and_frozen_shared_actor():
    torch.manual_seed(19)
    policy = EndpointPolicy(hidden=32)
    # A trained adapter has nonzero endpoint sensitivity; reproduce that condition
    # without an extra training run in the unit test.
    with torch.no_grad():
        policy.adapter.net[-1].weight.normal_(std=0.01)
    state = st.initial_state(2)
    state[:, st.OP] = torch.tensor([0.0, 0.0, 0.2])
    task = initial_endpoint_task(state)
    history = endpoint_features(state, task)[:, None].expand(-1, 3, -1).contiguous()
    goal = torch.zeros(2, 4, ENDPOINT_GOAL_DIM)
    goal[..., 50:55] = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])  # No thumb/opposing pair.
    # Place the intent at the current fingertips so the contact band is active and
    # the learned adapter (not the far-field approach bias) sets the PD targets.
    goal[..., 15:30] = history[:, -1:, :15]
    goal[..., 30:45] = torch.tensor([1.0, 0.0, 0.0]).repeat(5)
    goal[..., 45:50] = 0.01
    geometry = torch.zeros(2, st.GEOMETRY_DIM)
    context = torch.zeros(2, st.CONTEXT_DIM)
    context[:, 0], context[:, 13:15] = 0.15, 0.8
    context[:, 1:10] = (torch.eye(3) * 0.001).reshape(1, 9)
    model = WorldModel(hidden=32, projected_friction=True)
    model.requires_grad_(False)
    action, targets, _ = policy.act(history, goal, geometry, state)
    predicted = model.step(state, action, context, geometry, targets=targets)
    torch.testing.assert_close(predicted[:, st.TP], targets[:, :3])
    torch.testing.assert_close(predicted[:, st.TQ], targets[:, 3:7])
    torch.testing.assert_close(predicted[:, st.TJ], targets[:, 7:])
    loss = endpoint_observation(predicted)[:, :18].square().sum()
    loss.backward()
    assert torch.isfinite(policy.shared.net[-1].weight.grad).all()
    assert policy.shared.net[-1].weight.grad.norm() > 0
    policy.zero_grad(set_to_none=True)
    policy.freeze_shared()
    action, targets, _ = policy.act(history, goal, geometry, state)
    predicted = model.step(state, action, context, geometry, targets=targets)
    endpoint_observation(predicted)[:, :18].square().sum().backward()
    assert all(p.grad is None for p in policy.shared.parameters())
    assert any(p.grad is not None and p.grad.norm() > 0 for p in policy.adapter.parameters())
    assert all(p.grad is None for p in model.parameters())


def test_endpoint_bearing_accepts_actual_single_region_support_but_not_ballistic_lift():
    info = dict(
        weight=torch.ones(1),
        normal_load=torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        impulse=torch.zeros(1, 7, 3),
        slip=torch.zeros(1, 7),
        opposed=torch.zeros(1),
        clearance=torch.tensor([0.03]),
        dt=0.02,
    )
    info["impulse"][:, 1, 2] = 0.02
    reward = EndpointRewards.__new__(EndpointRewards)
    assert reward.bearing(info).item() == 1
    assert bearing_certificate(info, require_opposition=False).item()
    assert not bearing_certificate(info).item()  # Existing low-level task keeps its contract.
    info["impulse"].zero_()
    assert reward.bearing(info).item() == 0
    assert not bearing_certificate(info, require_opposition=False).item()


def test_endpoint_reward_does_not_reward_or_require_opposing_contact():
    reward = EndpointRewards.__new__(EndpointRewards)
    reward.cfg = Config(task="endpoint_trajectory", future_frames=4)
    reward.library = SimpleNamespace(
        landmark_valid=torch.ones(1, 12),
        fixed_intent_anchor=torch.zeros(1, 5, 3),
        fixed_intent_normal=torch.tensor([[[1.0, 0.0, 0.0]] * 5]),
        fixed_intent_radius=torch.ones(1, 5) * 0.01,
        fixed_intent_confidence=torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]]),
    )
    state = st.initial_state(1)
    task, ids = initial_endpoint_task(state), torch.tensor([0])
    local = dict(
        distance=torch.full((1, 16), 0.01),
        normal=torch.zeros(1, 16, 3),
        points=state[:, None, st.OP].expand(-1, 16, -1),
    )
    info = dict(
        weight=torch.ones(1),
        normal_load=torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]]),
        impulse=torch.zeros(1, 7, 3),
        slip=torch.zeros(1, 7),
        opposed=torch.zeros(1),
        clearance=torch.tensor([0.03]),
        dt=0.02,
    )
    info["impulse"][:, 2, 2] = 0.02
    single, _ = reward.potential(state, task, ids, None, info, local)
    # Same intent-finger load, plus an opposing thumb: opposition itself earns nothing.
    info["normal_load"][:] = torch.tensor([0.5, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    info["opposed"][:] = 1
    opposing, _ = reward.potential(state, task, ids, None, info, local)
    torch.testing.assert_close(single, opposing)


def test_endpoint_config_and_checkpoint_reject_incompatible_transfer():
    Config(task="endpoint_trajectory", future_frames=4).validate()
    with pytest.raises(ValueError, match="shared checkpoint"):
        Config(task="endpoint_trajectory", future_frames=4, endpoint_adapter_only=True).validate()
    check_endpoint_checkpoint(dict(version=ENDPOINT_CHECKPOINT_VERSION, schema=endpoint_metadata()))
    with pytest.raises(ValueError, match="Endpoint"):
        check_endpoint_checkpoint(dict(version=9, schema={}))


def test_adapter_consistency_compares_endpoints_in_the_true_object_frame():
    """Exact wrist/qpos targets must give zero FK error for any object pose.

    Regression: the loss once zero-filled the object pose when rebuilding the
    achieved state, comparing object-frame targets against an origin frame.
    """
    torch.manual_seed(0)
    policy = EndpointPolicy(32, 3, 4, adapter_hidden=16)
    state = st.initial_state(3)
    state[:, st.OP] = torch.tensor([0.3, -0.2, 0.05])
    state[:, st.OQ] = exp(torch.randn(3, 3))
    state[:, st.WP] = state[:, st.OP] + 0.1 * torch.randn(3, 3)
    state[:, st.WQ] = exp(torch.randn(3, 3))
    endpoints = endpoint_observation(state, policy.adapter.fk)[..., :24]
    drives = state[:, st.Q][:, st.DRIVES]
    exact = torch.cat((state[:, st.WP], state[:, st.WQ], drives), -1)
    policy.adapter.forward = lambda s, e: exact
    loss, position = policy.adapter_consistency(state, endpoints)
    assert float(position) < 1e-8
    assert float(loss) < 1e-5
