import numpy as np

from handmimic.models import state as st
from handmimic.retarget_check import first_sustained, split_phases, summarize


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
