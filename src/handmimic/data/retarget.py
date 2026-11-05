"""dex-retargeting free-base position IK; results are kinematic soft references."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from ..robot import HAND_URDF, DRIVE_JOINTS, JOINT_NAMES, InspireKinematics


def recipe(wrist, bases):
    x = bases.mean(0) - wrist
    x /= np.linalg.norm(x)
    y = bases[0] - bases[-1]
    y -= (y @ x) * x
    y /= np.linalg.norm(y)
    return np.stack((x, y, np.cross(x, y)), -1)


class Retargeter:
    def __init__(self):
        from dex_retargeting.retargeting_config import RetargetingConfig

        cfg = dict(
            type="position",
            urdf_path=str(HAND_URDF),
            add_dummy_free_joint=True,
            target_joint_names=list(DRIVE_JOINTS),
            target_link_names=["thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"] * 2
            + ["index_proximal", "middle_proximal", "ring_proximal", "pinky_proximal"],
            target_link_human_indices=[4, 8, 12, 16, 20] * 2 + [5, 9, 13, 17],
            low_pass_alpha=1.0,
        )
        self.seq = RetargetingConfig.from_dict(cfg).build()
        self.robot = self.seq.optimizer.robot
        self.names = list(self.robot.dof_joint_names)
        self.robot.compute_forward_kinematics(np.zeros(self.robot.dof))
        base = self.robot.get_link_pose(self.robot.get_link_index("base"))
        bases = np.stack(
            [
                (np.linalg.inv(base) @ self.robot.get_link_pose(self.robot.get_link_index(n)))[
                    :3, 3
                ]
                for n in ("index_proximal", "middle_proximal", "ring_proximal", "pinky_proximal")
            ]
        )
        self.cal = recipe(np.zeros(3), bases)
        self.base_id = self.robot.get_link_index("base")
        self.idx = np.array(cfg["target_link_human_indices"])

    def __call__(self, joints):
        self.seq.reset()
        R = recipe(joints[0, 0], joints[0, [5, 9, 13, 17]]) @ self.cal.T
        pos = np.r_[joints[0, 0], Rotation.from_matrix(R).as_euler("XYZ")]
        names = list(self.seq.optimizer.target_joint_names)
        for k in range(6):
            n = f"dummy_{'xyz'[k % 3]}_{'translation' if k < 3 else 'rotation'}_joint"
            self.seq.last_qpos[names.index(n)] = pos[k]
        out = []
        fk = InspireKinematics()
        for i, j in enumerate(joints):
            for _ in range(3 if i == 0 else 1):
                q = self.seq.retarget(j[self.idx].astype(np.float32))
            drives = q[[self.names.index(n) for n in DRIVE_JOINTS]]
            # Recompute physical mimic coordinates in exactly the simulator convention.
            expanded = fk.expand(torch.tensor(drives))
            full = np.array([expanded[n].item() for n in JOINT_NAMES])
            self.robot.compute_forward_kinematics(q)
            T = self.robot.get_link_pose(self.base_id)
            quat = Rotation.from_matrix(T[:3, :3]).as_quat()[[3, 0, 1, 2]]
            out.append(np.r_[T[:3, 3], quat, full])
        return np.asarray(out)
