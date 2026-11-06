"""Regression coverage for JSON-safe closed-loop evaluation results."""

import json

import numpy as np

from handmimic.evaluate import legacy_pose_threshold_success


def test_legacy_pose_threshold_is_json_serializable():
    result = legacy_pose_threshold_success(False, [0.02, 0.03], [0.1, 0.2])
    assert result is True
    assert type(result) is bool
    assert json.loads(json.dumps({"legacy_pose_threshold_success": result})) == {
        "legacy_pose_threshold_success": True
    }
    assert legacy_pose_threshold_success(True, [0.02], [0.1]) is False
    assert legacy_pose_threshold_success(False, [0.05], [0.1]) is False
    assert legacy_pose_threshold_success(False, [0.02], [0.5]) is False
    assert isinstance(np.mean([0.02]) < 0.04, np.bool_)
