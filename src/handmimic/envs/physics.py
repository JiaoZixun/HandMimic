"""Identical free-wrist scene and finite PD control in native MuJoCo and MJLab/Warp."""

from pathlib import Path
import numpy as np
import torch
import mujoco

from ..models import state as st
from ..robot import DRIVE_JOINTS, JOINT_NAMES
from ..rotations import apply, conj, log, mul


class HandObjectEnv:
    """A bucket has one collision mesh; many worlds/clips share its object identity.

    Wrist velocities: world linear, body angular (MuJoCo free-joint convention).
    Wrenches are capped and updated every physics substep; objects are never driven.
    """

    def __init__(self, scene, num_envs=1, backend="native", device="cpu", dt=0.02, substeps=10):
        self.n, self.device, self.backend = num_envs, torch.device(device), backend
        self.substeps, self.dt = substeps, dt
        self.model = mujoco.MjModel.from_xml_path(str(Path(scene).resolve()))
        self.model.opt.timestep = dt / substeps
        self.root = self.model.body("base").id
        self.obj = self.model.body("object").id
        self.jq = [self.model.jnt_qposadr[self.model.joint(j).id] for j in JOINT_NAMES]
        self.jd = [self.model.jnt_dofadr[self.model.joint(j).id] for j in JOINT_NAMES]
        self.oq = int(self.model.jnt_qposadr[self.model.joint("object_free").id])
        self.od = int(self.model.jnt_dofadr[self.model.joint("object_free").id])
        self.fa = [self.model.actuator(f"{j}_position").id for j in DRIVE_JOINTS]
        self.memory = st.initial_state(num_envs, device)[..., 50:].clone()
        if backend == "warp":
            from mjlab.sim import Simulation, SimulationCfg, MujocoCfg

            cfg = SimulationCfg(
                njmax=1024,
                nconmax=256,
                mujoco=MujocoCfg(
                    timestep=dt / substeps, iterations=50, ls_iterations=20, cone="elliptic"
                ),
            )
            self.sim = Simulation(num_envs, cfg, model=self.model, device=str(device))
            self.d = self.sim.data
        elif backend == "native":
            self.datas = [mujoco.MjData(self.model) for _ in range(num_envs)]
        else:
            raise ValueError(f"unknown backend {backend}")

        from .contacts import ContactReader

        self.contacts = ContactReader(self)

    def state(self):
        if self.backend == "warp":
            q, v = self.d.qpos, self.d.qvel
        else:
            q = torch.as_tensor(
                np.stack([d.qpos.copy() for d in self.datas]),
                device=self.device,
                dtype=torch.float32,
            )
            v = torch.as_tensor(
                np.stack([d.qvel.copy() for d in self.datas]),
                device=self.device,
                dtype=torch.float32,
            )
        return torch.cat(
            (
                q[:, :7],
                q[:, self.jq],
                v[:, :6],
                v[:, self.jd],
                q[:, self.oq : self.oq + 7],
                v[:, self.od : self.od + 6],
                self.memory,
            ),
            -1,
        ).clone()

    def reset(self, states, ids=None):
        ids = torch.arange(self.n, device=self.device) if ids is None else ids
        states = states.to(self.device)
        if not len(ids):
            return
        q = torch.zeros(len(ids), self.model.nq, device=self.device)
        v = torch.zeros(len(ids), self.model.nv, device=self.device)
        q[:, :7], q[:, self.jq] = states[:, :7], states[:, st.Q]
        q[:, self.oq : self.oq + 7] = states[:, 37:44]
        # Feasible reset candidates are stationary: no derivative of a kinematic demo.
        self.memory[ids] = torch.cat(
            (
                states[:, st.WP],
                states[:, st.WQ],
                states[:, st.Q][:, st.DRIVES.to(self.device)],
                torch.zeros(len(ids), 12, device=self.device),
            ),
            -1,
        )
        if self.backend == "warp":
            self.d.qpos[ids], self.d.qvel[ids] = q, v
            self.d.qacc_warmstart[ids] = 0
            self.d.ctrl[ids] = 0
            self.d.xfrc_applied[ids] = 0
            self.sim.forward()
        else:
            for k, i in enumerate(ids.tolist()):
                d = self.datas[i]
                mujoco.mj_resetData(self.model, d)
                d.qpos[:] = q[k].cpu().numpy()
                mujoco.mj_forward(self.model, d)
        self._set_fingers(self.memory[:, 7:13])

    def _set_fingers(self, targets):
        if self.backend == "warp":
            self.d.ctrl[:, self.fa] = targets
        else:
            for i, d in enumerate(self.datas):
                d.ctrl[self.fa] = targets[i].cpu().numpy()

    def step(self, actions):
        before = self.state()
        p, q, j = st.action_targets(before, actions)
        self._set_fingers(j)
        self.contacts.clear()
        bad_warning = mujoco.mjtWarning.mjWARN_BADQACC
        warning_before = (
            [d.warning[bad_warning].number for d in self.datas]
            if self.backend == "native"
            else None
        )
        for _ in range(self.substeps):
            s = self.state()
            force = (400 * (p - s[:, st.WP]) - 40 * s[:, st.WV]).clamp(-60, 60)
            # Quaternion error and free-joint angular velocity are both in body frame.
            torque_b = (20 * log(mul(conj(s[:, st.WQ]), q)) - s[:, st.WW]).clamp(-4, 4)
            torque = apply(s[:, st.WQ], torque_b)
            wrench = torch.cat((force, torque), -1)
            if self.backend == "warp":
                self.d.xfrc_applied[:, self.root, :] = wrench
                self.sim.step()
            else:
                for i, d in enumerate(self.datas):
                    d.xfrc_applied[self.root] = wrench[i].cpu().numpy()
                    mujoco.mj_step(self.model, d)
            self.contacts.collect()
        self.memory = torch.cat((p, q, j, actions.clamp(-1, 1)), -1).detach()
        after = self.state()
        valid = torch.isfinite(after).all(-1) & (after[:, :50].abs().max(-1).values < 1e3)
        valid &= (after[:, st.WV].norm(dim=-1) < 10) & (after[:, st.WW].norm(dim=-1) < 200)
        valid &= after[:, st.QD].abs().max(-1).values < 200
        if warning_before is not None:
            valid &= torch.tensor(
                [
                    d.warning[bad_warning].number == old
                    for d, old in zip(self.datas, warning_before)
                ],
                device=self.device,
            )
        return after, {"valid": valid, "contacts": self.contacts.read()}

    def reset_clearance(self, s, hand_only=False):
        """Native collision query for RSI; never install penetrating contact demos."""
        d = mujoco.MjData(self.model)
        x = s.detach().cpu().numpy()
        d.qpos[:7], d.qpos[self.jq] = x[:7], x[st.Q]
        d.qpos[self.oq : self.oq + 7] = x[37:44]
        mujoco.mj_forward(self.model, d)
        table = self.model.geom("table").id

        def include(c):
            bodies = {self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]}
            return not hand_only or not (self.obj in bodies and table in (c.geom1, c.geom2))

        return min((c.dist for c in d.contact[: d.ncon] if include(c)), default=1.0)

    def close(self):
        if hasattr(self, "sim"):
            del self.sim, self.d
        if hasattr(self, "datas"):
            self.datas.clear()


NativeHandObjectEnv = HandObjectEnv
