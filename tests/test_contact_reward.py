"""CPU checks for continuous contact rewards and imagination-only safeguards."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from handmimic.config import Config
from handmimic.endpoint_task import (
    CONTACT_ABSENT_LOAD,
    CONTACT_ABSENT_STEPS,
    CONTACT_LOAD_TARGET,
    EndpointRewards,
    contact_absence_step,
    initial_endpoint_task,
)
from handmimic.models import state as st
from handmimic.object_trainer import ObjectTrajectoryTrainer, actor_update_allowed


def _contact_case(edge=(-0.005,) * 5, confidence=(1.0,) * 5, radius=0.01):
    reward = EndpointRewards.__new__(EndpointRewards)
    reward.cfg = Config(task="endpoint_trajectory", future_frames=4, device="cpu")
    reward.library = SimpleNamespace(
        landmark_valid=torch.ones(1, 12),
        fixed_intent_anchor=torch.zeros(1, 5, 3),
        fixed_intent_normal=torch.tensor([[[1.0, 0.0, 0.0]] * 5]),
        fixed_intent_radius=torch.full((1, 5), radius),
        fixed_intent_confidence=torch.tensor([confidence]),
    )
    state = st.initial_state(1)
    points = state[:, None, st.OP].expand(-1, 16, -1).clone()
    points[:, :5, 0] += torch.tensor(edge) + radius
    return reward, state, torch.tensor([0]), dict(points=points)


def _info(load, weight=1.0):
    return dict(
        normal_load=load,
        weight=torch.tensor([weight]),
        impulse=torch.zeros(1, 7, 3),
        slip=torch.zeros(1, 7),
        opposed=torch.zeros(1),
        clearance=torch.zeros(1),
        dt=0.02,
    )


@pytest.mark.parametrize("weight", [0.2, 1.0, 2.0])
def test_contact_match_rises_with_in_region_force_and_saturates(weight):
    reward, state, ids, local = _contact_case()
    scores = []
    for fraction in (0.0, 0.125, 0.25, CONTACT_LOAD_TARGET, 2 * CONTACT_LOAD_TARGET):
        load = torch.full((1, 7), fraction * weight)
        scores.append(reward.contact_match(state, ids, _info(load, weight), local).item())
    assert scores == pytest.approx([0.0, 0.15625, 0.5, 1.0, 1.0], abs=1e-6)
    assert scores[0] < scores[1] < scores[2] < scores[3]
    assert scores[3] == scores[4]


def test_out_of_region_fingers_do_not_contribute_with_or_without_load():
    reward, state, ids, local = _contact_case(edge=(0.04,) * 5, confidence=(0, 1, 0, 0, 0))
    scores = []
    for load in (0.0, 0.25, CONTACT_LOAD_TARGET):
        normal_load = torch.tensor([[100.0, load, 100.0, 100.0, 100.0, 0.0, 0.0]])
        scores.append(reward.contact_match(state, ids, _info(normal_load), local).item())
    assert scores == pytest.approx([0.0, 0.0, 0.0], abs=2e-6)


def test_contact_match_is_monotone_along_contact_forming_approach():
    scores = []
    potential_contact_terms = []
    for edge, load in ((0.05, 0.0), (0.01, 0.0), (-0.005, 0.0), (-0.005, 0.25), (-0.005, 0.5)):
        reward, state, ids, local = _contact_case(edge=(edge, 0.04, 0.04, 0.04, 0.04),
                                                   confidence=(1, 0, 0, 0, 0))
        normal_load = torch.tensor([[load, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        info = _info(normal_load)
        score = reward.contact_match(state, ids, info, local).item()
        _, terms = reward.potential(state, initial_endpoint_task(state), ids, None, info, local)
        scores.append(score)
        potential_contact_terms.append(0.5 * terms["contact_match"].item())

    assert scores == pytest.approx([0.0, 0.0, 0.0, 0.5, 1.0], abs=1e-6)
    assert scores[0] == 0.0
    assert all(after >= before for before, after in zip(scores, scores[1:]))
    assert all(after >= before for before, after in zip(potential_contact_terms, potential_contact_terms[1:]))


def test_contact_match_has_positive_force_gradient_before_bearing():
    reward, state, ids, local = _contact_case(confidence=(0, 1, 0, 0, 0))
    load = torch.full((1, 7), 0.25, requires_grad=True)
    info = _info(load)
    assert reward.bearing(info).item() == 0
    score = reward.contact_match(state, ids, info, local)
    gradient = torch.autograd.grad(score.sum(), load)[0]
    assert torch.isfinite(gradient).all()
    assert gradient[0, 1] > 0
    assert torch.count_nonzero(gradient).item() == 1


def test_contact_labels_respect_neutral_band_and_confidence_boundary():
    reward, state, ids, local = _contact_case(
        edge=(0.0, 0.01, 0.02, 0.0, 0.0),
        confidence=(0.051, 1.0, 1.0, 0.05, 0.0),
        radius=0.0,
    )
    load = torch.tensor([[0.5, 0.5, 0.0, 0.0, 0.0, 100.0, 100.0]])
    score = reward.contact_match(state, ids, _info(load), local)
    torch.testing.assert_close(score, torch.tensor([1.0 / (3.0 + 1e-6)]))
    load[0, 1] = 0.0
    torch.testing.assert_close(reward.contact_match(state, ids, _info(load), local), score)
    load[0, 2] = CONTACT_LOAD_TARGET
    assert reward.contact_match(state, ids, _info(load), local).item() == pytest.approx(1.0 / 3.0, abs=1e-6)


@pytest.mark.parametrize("confidence, edge", [((0.0,) * 5, (-0.005,) * 5), ((1.0,) * 5, (0.01,) * 5)])
def test_contact_match_is_zero_when_all_labels_are_masked(confidence, edge):
    reward, state, ids, local = _contact_case(edge=edge, confidence=confidence)
    score = reward.contact_match(state, ids, _info(torch.ones(1, 7)), local)
    assert score.item() == 0


def test_contact_match_clamps_negative_load_and_small_weight():
    reward, state, ids, local = _contact_case()
    negative = reward.contact_match(state, ids, _info(torch.full((1, 7), -1.0)), local)
    small_weight = reward.contact_match(state, ids, _info(torch.full((1, 7), 0.0025), 0.0), local)
    assert negative.item() == 0
    assert small_weight.item() == pytest.approx(0.5, abs=1e-6)


def test_signed_labels_preserve_existing_smoothed_intent_terms():
    reward, state, ids, local = _contact_case()
    distance, edge, weights = reward.intent_terms(state, ids, local)
    signed_distance, signed_edge, signed_weights = reward.intent_terms(state, ids, local, signed=True)
    assert (edge > 0).all()
    assert (signed_edge < 0).all()
    torch.testing.assert_close(distance, signed_distance)
    torch.testing.assert_close(weights, signed_weights)


@pytest.mark.parametrize("thumb_confidence", [0.0, 0.05, 0.051, 1.0])
def test_potential_adds_exact_contact_weights_and_continuous_thumb_opposition(thumb_confidence):
    reward, state, ids, local = _contact_case(confidence=(thumb_confidence, 1, 1, 1, 1))
    info = _info(torch.full((1, 7), 0.25))
    info["opposed"] = torch.tensor([0.25], requires_grad=True)
    phi, terms = reward.potential(state, initial_endpoint_task(state), ids, None, info, local)
    thumb_valid = float(thumb_confidence > 0.05)
    assert terms["contact_match"].item() == pytest.approx(0.5, abs=1e-6)
    assert terms["contact_opposition"].item() == pytest.approx(0.25 * thumb_valid)
    assert terms["opposition"].item() == 0
    existing_phi = (terms["reach"] + 0.5 * terms["affordance"] + 0.3 * terms["intent_contact"]
                    + terms["support"] + 1.2 * terms["path"] + 0.5 * terms["reference_tracking"])
    torch.testing.assert_close(phi, existing_phi + 0.5 * terms["contact_match"] + 0.3 * terms["contact_opposition"])
    gradient = torch.autograd.grad(phi.sum(), info["opposed"])[0]
    assert gradient.item() == pytest.approx(0.3 * thumb_valid)


def _absence_inputs():
    return dict(
        edge=torch.zeros(1, 5),
        confidence=torch.ones(1, 5),
        normal_load=torch.zeros(1, 7),
        weight=torch.ones(1),
    )


def test_absence_truncates_on_tenth_step_and_masks_future_rewards_and_bootstrap():
    counter, survival = torch.zeros(1, dtype=torch.long), torch.ones(1)
    inputs = _absence_inputs()
    inputs["normal_load"][:, 5:] = 100  # Palm and table cannot satisfy finger contact.
    objective = torch.zeros(1)
    for step in range(1, CONTACT_ABSENT_STEPS + 3):
        objective = objective + survival
        counter, survival = contact_absence_step(counter, survival, **inputs)
        assert counter.item() == step
        assert survival.item() == (1.0 if step < CONTACT_ABSENT_STEPS else 0.0)
    # The last transition retains its ordinary reward; truncation adds no failure cost.
    objective = objective + survival * 123.0
    assert objective.item() == CONTACT_ABSENT_STEPS
    inputs["normal_load"][:, 0] = 1
    counter, survival = contact_absence_step(counter, survival, **inputs)
    assert counter.item() == 0
    assert survival.item() == 0  # Later contact cannot resurrect a truncated sample.


def test_non_absent_step_resets_counter_before_truncation():
    counter, survival = torch.zeros(1, dtype=torch.long), torch.ones(1)
    inputs = _absence_inputs()
    for _ in range(CONTACT_ABSENT_STEPS - 1):
        counter, survival = contact_absence_step(counter, survival, **inputs)
    inputs["normal_load"][:, 0] = CONTACT_ABSENT_LOAD
    counter, survival = contact_absence_step(counter, survival, **inputs)
    assert counter.item() == 0 and survival.item() == 1
    inputs["normal_load"].zero_()
    for _ in range(CONTACT_ABSENT_STEPS - 1):
        counter, survival = contact_absence_step(counter, survival, **inputs)
    assert counter.item() == CONTACT_ABSENT_STEPS - 1 and survival.item() == 1
    counter, survival = contact_absence_step(counter, survival, **inputs)
    assert survival.item() == 0


def test_absence_counters_are_per_sample_and_require_expected_contact():
    counter = torch.full((4,), CONTACT_ABSENT_STEPS - 1, dtype=torch.long)
    survival = torch.ones(4)
    edge = torch.tensor([[0.02] * 5, [0.021] * 5, [0.0] * 5, [0.0] * 5])
    confidence = torch.tensor([[1.0] * 5, [1.0] * 5, [0.05] * 5, [1.0] * 5])
    load = torch.zeros(4, 7)
    load[3, 1] = 2 * CONTACT_ABSENT_LOAD
    updated_counter, updated_survival = contact_absence_step(
        counter, survival, edge, confidence, load, torch.full((4,), 2.0)
    )
    torch.testing.assert_close(updated_counter, torch.tensor([10, 0, 0, 0]))
    torch.testing.assert_close(updated_survival, torch.tensor([0.0, 1.0, 1.0, 1.0]))
    torch.testing.assert_close(counter, torch.full((4,), 9, dtype=torch.long))
    torch.testing.assert_close(survival, torch.ones(4))


@pytest.mark.parametrize("trust", [None, 0.0, 0.59, 0.6, 1.0])
def test_default_trust_gate_allows_actor_update(trust):
    assert Config().contact_trust_min == 0.0
    assert actor_update_allowed(0.0, trust)


@pytest.mark.parametrize("trust, allowed", [(None, False), (0.0, False), (0.59, False), (0.6, True), (1.0, True)])
def test_enabled_trust_gate_uses_existing_measurement(trust, allowed):
    assert actor_update_allowed(0.6, trust) is allowed


@pytest.mark.parametrize("trust_state", ["unset", None, 0.0, 0.59])
def test_low_or_missing_trust_skips_whole_actor_update_before_replay_access(trust_state):
    trainer = ObjectTrajectoryTrainer.__new__(ObjectTrajectoryTrainer)
    trainer.cfg = Config(contact_trust_min=0.6, device="cpu")
    trainer.actor_updates = 0
    if trust_state != "unset":
        trainer.last_action_trust = trust_state
    assert trainer.actor_update() == dict(actor_skipped_trust=1)
    assert trainer.actor_updates == 0


def test_v5_config_preserves_v4_settings_with_distinct_output_and_trust_gate():
    root = Path(__file__).resolve().parents[1]
    v4 = Config.load(root / "configs/can_endpoint_v4_500.yaml")
    v5 = Config.load(root / "configs/can_endpoint_v5_500.yaml")
    assert v5.contact_trust_min == 0.5
    assert v5.run_dir == v4.run_dir.replace("v4", "v5")
    expected = asdict(v4) | dict(contact_trust_min=0.5, run_dir=v5.run_dir)
    assert asdict(v5) == expected
