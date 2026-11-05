"""Fail-closed versions: v1 artifacts remain comparison artifacts, never training inputs."""

CACHE_VERSION = 2
CHECKPOINT_VERSION = 2
REPLAY_VERSION = 2
STATE_VERSION = "freejoint-origin-body-angular-v2"
ACTION_VERSION = "wrist-increment-absolute-six-fingers-v2"
MODEL_VERSION = "joint-hand-contact-com-impulse-v2"
TASK_VERSION = "continuous-enclosure-bearing-clock-v2"


def metadata():
    return dict(
        derived_reference_revision=2,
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
