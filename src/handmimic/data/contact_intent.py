"""One static, robot-independent contact-region intersection per HOI clip.

Time is used only during preprocessing. No contact schedule or source hand pose
is part of the resulting policy condition.
"""

import numpy as np
from scipy.spatial.transform import Rotation


INTENT_VERSION = 1
CONTACT_DISTANCE = 0.015
CONTACT_CONFIDENCE = 0.05
MIN_CONTACT_FRAMES = 3


def contact_to_carry_interval(transforms, finger_distance, confidence):
    """First sustained contact through the first three frames of held motion.

    Motion is >= 8 mm or >= 4 degrees relative to contact onset, observed on
    three consecutive contact frames. Release/missing MANO interrupts the
    interval. Thresholds describe HOI geometry, never robot bearing success.
    """
    valid = np.isfinite(finger_distance) & (finger_distance <= CONTACT_DISTANCE)
    contact = (valid & (confidence >= CONTACT_CONFIDENCE)).any(-1)
    edges = np.diff(np.r_[False, contact, False].astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    for start, end in zip(starts, ends):
        if end - start < MIN_CONTACT_FRAMES:
            continue
        position = np.linalg.norm(transforms[start:end, :3, 3] - transforms[start, :3, 3], axis=-1)
        relative = transforms[start, :3, :3].T @ transforms[start:end, :3, :3]
        angle = Rotation.from_matrix(relative).magnitude()
        moved = (position >= 0.008) | (angle >= np.deg2rad(4))
        sustained = np.convolve(
            moved.astype(np.int32), np.ones(MIN_CONTACT_FRAMES, np.int32), mode="valid"
        )
        reached = np.flatnonzero(sustained == MIN_CONTACT_FRAMES)
        if len(reached):
            return int(start), int(start + reached[0] + MIN_CONTACT_FRAMES)
    raise ValueError("no continuous HOI contact-to-held-motion interval")


def intersect_contact_regions(
    transforms,
    region,
    radius,
    confidence,
    finger_distance,
    surface_points,
    surface_normals,
    source_time,
):
    """Intersect each finger's observed patches on the sampled object surface.

    Only geometrically contacting, confident observations constrain a finger.
    A finger needs at least two such observations. Empty intersections are
    masked; only a completely empty intent makes the clip unusable. The
    returned center is a surface sample, and radius is the conservative margin
    inside *all* contributing balls, never a union or averaged trajectory.
    """
    start, end = contact_to_carry_interval(transforms, finger_distance, confidence)
    anchor = np.zeros((5, 3), np.float32)
    normal = np.zeros_like(anchor)
    fixed_radius = np.zeros(5, np.float32)
    fixed_confidence = np.zeros(5, np.float32)
    counts = np.zeros(5, np.int32)
    constraints = np.zeros(5, np.int32)
    for finger in range(5):
        selected = (
            (confidence[start:end, finger] >= CONTACT_CONFIDENCE)
            & np.isfinite(finger_distance[start:end, finger])
            & (finger_distance[start:end, finger] <= CONTACT_DISTANCE)
        )
        indices = np.flatnonzero(selected) + start
        constraints[finger] = len(indices)
        if len(indices) < 2:
            continue
        distances = np.linalg.norm(surface_points[None] - region[indices, finger, None], axis=-1)
        margin = (radius[indices, finger, None] - distances).min(0)
        intersection = np.isfinite(margin) & (margin > 0)
        counts[finger] = int(intersection.sum())
        if not counts[finger]:
            continue
        center = int(np.argmax(np.where(intersection, margin, -np.inf)))
        anchor[finger] = surface_points[center]
        normal[finger] = surface_normals[center]
        fixed_radius[finger] = margin[center]
        fixed_confidence[finger] = confidence[indices, finger].min()
    return dict(
        fixed_intent_version=np.int32(INTENT_VERSION),
        fixed_intent_anchor=anchor,
        fixed_intent_normal=normal,
        fixed_intent_radius=fixed_radius,
        fixed_intent_confidence=fixed_confidence,
        fixed_intent_interval=np.asarray([start, end], np.int32),
        fixed_intent_source_time=np.asarray([source_time[start], source_time[end - 1]], np.float64),
        fixed_intent_source_frames=np.rint(
            np.asarray([source_time[start], source_time[end - 1]]) * 30
        ).astype(np.int32),
        fixed_intent_surface_count=counts,
        fixed_intent_constraint_count=constraints,
        fixed_intent_valid=np.bool_(fixed_confidence.max() >= CONTACT_CONFIDENCE),
    )
