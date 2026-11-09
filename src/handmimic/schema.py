"""Fail-closed versions: v1 artifacts remain comparison artifacts, never training inputs."""

CACHE_VERSION = 3
CHECKPOINT_VERSION = 3
REPLAY_VERSION = 3
STATE_VERSION = "freejoint-origin-body-angular-v2"
ACTION_VERSION = "wrist-increment-stage-conditioned-six-fingers-v3"
MODEL_VERSION = "joint-hand-contact-com-impulse-v3"
TASK_VERSION = "event-gated-contact-intent-clock-v3"

OBJECT_REFERENCE_VERSION = 106
OBJECT_CHECKPOINT_VERSION = 8


def object_metadata():
    return dict(
        reference="object_reference_v6-complete-temporal-affordance-external-clock",
        task="external-clock-potential-reward-v4",
        action="smooth-bounded-inspire-policy-only-v3",
        replay=6,
        model="projected-friction-com-impulse-v4",
        state=STATE_VERSION,
    )


def check_object_checkpoint(checkpoint):
    if (
        checkpoint.get("version") != OBJECT_CHECKPOINT_VERSION
        or checkpoint.get("schema") != object_metadata()
    ):
        raise ValueError(
            "Object trajectory task requires its own v8 checkpoint; legacy weights are incompatible"
        )


def metadata():
    return dict(
        derived_reference_revision=3,
        cache=CACHE_VERSION,
        replay=REPLAY_VERSION,
        state=STATE_VERSION,
        action=ACTION_VERSION,
        model=MODEL_VERSION,
        task=TASK_VERSION,
    )


def check_checkpoint(checkpoint):
    if checkpoint.get("version") != CHECKPOINT_VERSION or checkpoint.get("schema") != metadata():
        raise ValueError(
            "Incompatible checkpoint: v1 is for baseline comparison only; "
            "start an independent v2 run with newly prepared v2 references."
        )
