import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from handmimic.origin_supermimic.grasp_reference import audit, phase_priors


class GraspReferenceTests(unittest.TestCase):
    def setUp(self):
        self.poses = np.zeros((24, 75), dtype=np.float32)
        self.poses[:, [3, 40]] = 1
        self.poses[:, 0] = 0.15
        self.contacts = np.zeros((24, 5), dtype=np.float32)

    def test_release_uses_prior_contact_window(self):
        self.contacts[5:19, 0] = 0.8
        self.poses[11:19, 39] = 0.10
        result = phase_priors(self.poses, self.contacts, 0.02)
        self.assertEqual(result["touch_frame"], 5)
        self.assertEqual(result["lift_frame"], 11)
        self.assertFalse(result["source_last_frame_contact_prior"])
        self.assertGreater(result["grasp_prior_frames"], 0)

    def test_absent_or_brief_contact_never_creates_a_phase(self):
        self.contacts[-3:, 0] = 1
        self.poses[11:, 39] = 0.10
        result = phase_priors(self.poses, self.contacts, 0.02)
        self.assertIsNone(result["touch_frame"])
        self.assertIsNone(result["lift_frame"])
        self.assertIsNone(result["object_relative_wrist_direction"])

    def test_wrist_direction_uses_object_frame(self):
        self.poses[:, 40:44] = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
        self.contacts[5:, 2] = 1
        self.poses[10:, 39] = 0.10
        result = phase_priors(self.poses, self.contacts, 0.02)
        self.assertTrue(result["source_last_frame_contact_prior"])
        d = result["object_relative_wrist_direction"]
        self.assertAlmostEqual(d[0], 0)
        self.assertLess(d[1], -0.8)

    def test_audit_rejects_duplicate_source(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            manifest = path / "manifest.json"
            groups = {split: [f"subject/{split}"] for split in ("train", "val", "test")}
            for split, (source,) in groups.items():
                (path / split).mkdir()
                np.savez(
                    path / split / f"subject__{split}.npz",
                    raw_states=self.poses, contacts=self.contacts, dt=np.float32(0.02),
                    object_id=1, source=source, source_start=0,
                )
            manifest.write_text(json.dumps({"object_id": 1, "splits": groups}))
            self.assertEqual(audit(path, manifest)["splits"]["test"][0]["frames"], 24)
            groups["test"] = groups["train"]
            manifest.write_text(json.dumps({"object_id": 1, "splits": groups}))
            with self.assertRaisesRegex(ValueError, "duplicate source"):
                audit(path, manifest)


if __name__ == "__main__":
    unittest.main()
