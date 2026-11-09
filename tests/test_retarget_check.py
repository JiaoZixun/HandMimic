import numpy as np

from handmimic.models import state as st
from handmimic.retarget_check import first_sustained, playback_frames, split_phases, summarize


def test_sequential_phases_use_sustained_contact_and_lift():
    states = st.initial_state(40).numpy()
    states[3, st.OP] = [0, 0, 0.1]  # isolated lift noise must not start transport
    states[25:, st.OP] = [0, 0, 0.04]
    contacts = np.zeros((40, 5))
    contacts[2, 0] = 1  # isolated contact noise must not end approach
    contacts[10:, 0] = 1
    phases = split_phases(states, contacts, 0.02, source_start=30)
    assert [(p["start_frame"], p["end_frame_exclusive"]) for p in phases.values()] == [
        (0, 10), (10, 25), (25, 40)
    ]
    assert phases["transport"]["source_start_s"] == 1.5
    assert first_sustained([True, True], frames=5) is None


def test_follow_metric_rejects_free_fall_even_with_small_position_error():
    # Matching object poses alone cannot establish that the hand carries it.
    states = st.initial_state(30).numpy()
    states[:, st.OP] = [0, 0, 0.04]
    phase = dict(start_frame=0, end_frame_exclusive=30, frames=30)
    clip = dict(states=states, dt=0.02, phases={"transport": phase}, source="synthetic",
                split="test", path="synthetic.npz", sha256="", object_id=1)
    arrays = dict(states=states.copy(), weight=np.ones(30), normal_load=np.zeros((30, 7)),
                  valid=np.ones(30, bool), clearance=np.full(30, 0.04),
                  table_support_ratio=np.zeros(30), hand_support_ratio=np.zeros(30),
                  bearing=np.zeros(30, bool), penetration=np.zeros(30))
    result = summarize(clip, "transport_only", np.arange(30), arrays, 0)
    assert not result["carried_and_followed"]
    assert result["failure_reason"] == "never_established_transport_support"
    arrays["normal_load"][:, 1] = 1
    result = summarize(clip, "transport_only", np.arange(30), arrays, 0)
    assert result["carried_and_followed"]
    arrays["table_support_ratio"][:] = 1
    assert not summarize(clip, "transport_only", np.arange(30), arrays, 0)["carried_and_followed"]


def test_reverse_transport_scoring_stops_before_intentional_release():
    states = st.initial_state(40).numpy()
    states[:, st.OP] = [0, 0, 0.1]
    states[:, 37] = np.arange(40) * 0.001
    phase = dict(start_frame=10, end_frame_exclusive=40, frames=30)
    clip = dict(states=states, dt=0.02, phases={"transport": phase}, source="synthetic",
                split="test", path="synthetic.npz", sha256="", object_id=1)
    frames = playback_frames(clip, "reverse_full")
    assert frames.tolist() == list(range(39, -1, -1))
    actual = states[frames].copy()
    actual[frames < 10, st.OP] = [1, 1, 0]  # Later release must not spoil stage 3 results.
    load = np.zeros((40, 7))
    load[frames >= 10, 1] = 1
    arrays = dict(states=actual, weight=np.ones(40), normal_load=load,
                  valid=np.ones(40, bool), clearance=np.full(40, 0.1),
                  table_support_ratio=np.zeros(40), hand_support_ratio=np.ones(40),
                  bearing=frames >= 10, penetration=np.zeros(40))
    result = summarize(clip, "reverse_full", frames, arrays, 0)
    assert result["expected_transport_steps"] == 29
    assert result["carried_and_followed"]
    assert result["transport_final_object_error_m"] == 0
    np.testing.assert_allclose(result["transport_object_net_motion_m"], [-0.029, 0, 0], atol=1e-7)
    assert result["drop_event"] is None
    assert result["post_stage3_release_event"]["source_frame"] == 9


def test_final_hold_measures_fall_latency_in_positive_physics_time():
    states = st.initial_state(30).numpy()
    states[:, st.OP] = [0, 0, 0.1]
    clip = dict(states=states, dt=0.02,
                phases={"transport": dict(start_frame=10, end_frame_exclusive=30)},
                source="synthetic", split="test", path="synthetic.npz", sha256="", object_id=1)
    frames = playback_frames(clip, "final_hold")
    assert len(frames) == 101 and (frames == 29).all()
    actual = states[frames].copy()
    actual[4:, 39] -= 0.03
    arrays = dict(states=actual, weight=np.ones(101), normal_load=np.zeros((101, 7)),
                  valid=np.ones(101, bool), clearance=np.full(101, 0.07),
                  table_support_ratio=np.zeros(101), hand_support_ratio=np.zeros(101),
                  bearing=np.zeros(101, bool), penetration=np.zeros(101))
    result = summarize(clip, "final_hold", frames, arrays, 0)
    assert result["time_to_drop_s"] == 0.08
    assert result["drop_event"]["confirmation_elapsed_s"] == 0.16
    assert result["observation_duration_s"] == 2.0
    assert not result["drop_time_right_censored"]
    # A shifted object can still be held: displacement alone is not a drop.
    arrays["normal_load"][:, 1] = 1
    arrays["hand_support_ratio"][:] = 1
    supported = summarize(clip, "final_hold", frames, arrays, 0)
    assert supported["downward_slip_event"]["elapsed_s"] == 0.08
    assert supported["time_to_drop_s"] is None
    assert supported["drop_time_right_censored"]
