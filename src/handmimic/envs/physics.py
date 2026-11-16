"""Identical free-wrist scene and finite PD control in native MuJoCo and MJLab/Warp."""

from pathlib import Path
import numpy as np
import torch
import mujoco

from ..models import state as st
from ..robot import DRIVE_JOINTS, JOINT_NAMES
from ..rotations import apply, conj, log, mul


TABLE_TORSION = 0.005  # m
TABLE_ROLLING = 0.002  # m


class HandObjectEnv:
    """A bucket has one collision mesh; many worlds/clips share its object identity.

    Wrist velocities: world linear, body angular (MuJoCo free-joint convention).
    Wrenches are capped and updated every physics substep; objects are never driven.
    """

    def __init__(
        self,
        scene,
        num_envs=1,
        backend="native",
        device="cpu",
        dt=0.02,
        substeps=10,
        smooth_actions=False,
        capture_control=True,
        model=None,
    ):
        self.n, self.device, self.backend = num_envs, torch.device(device), backend
        self.substeps, self.dt = substeps, dt
        self.smooth_actions = smooth_actions
        self.capture_control = capture_control
        self.control_graph = None
        self.model = (
            model if model is not None else mujoco.MjModel.from_xml_path(str(Path(scene).resolve()))
        )
        self.model.opt.timestep = dt / substeps
        # The generated scene uses condim=3 everywhere, which has no rolling or
        # torsional resistance: a can lying on its side never comes to rest. Give
        # only the table contacts (object-table, hand-table) condim 6 with small
        # torsional/rolling friction; MuJoCo uses the max condim/friction of the
        # pair, so hand-object contacts are unchanged.
        table = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table")
        if table >= 0:
            self.model.geom_condim[table] = 6
            self.model.geom_friction[table, 1:] = (TABLE_TORSION, TABLE_ROLLING)
        self.root = self.model.body("base").id
        self.obj = self.model.body("object").id
        self.jq = [self.model.jnt_qposadr[self.model.joint(j).id] for j in JOINT_NAMES]
        self.jd = [self.model.jnt_dofadr[self.model.joint(j).id] for j in JOINT_NAMES]
        self.oq = int(self.model.jnt_qposadr[self.model.joint("object_free").id])
        self.od = int(self.model.jnt_dofadr[self.model.joint("object_free").id])
        self.fa = [self.model.actuator(f"{j}_position").id for j in DRIVE_JOINTS]
        self.context = st.physical_context(self.model, self.obj, dt, device).expand(num_envs, -1)
        # Recover collision vertices in the free-joint body frame. MuJoCo mesh
        # vertices are centered in their principal-axis geom frames.
        dd = mujoco.MjData(self.model)
        dd.qpos[self.oq : self.oq + 7] = [0, 0, 0, 1, 0, 0, 0]
        mujoco.mj_forward(self.model, dd)
        vertices = []
        for g in range(self.model.ngeom):
            if self.model.geom_bodyid[g] == self.obj:
                mid = self.model.geom_dataid[g]
                a, b = self.model.mesh_vertadr[mid], self.model.mesh_vertnum[mid]
                vertices.append(
                    self.model.mesh_vert[a : a + b] @ dd.geom_xmat[g].reshape(3, 3).T
                    + dd.geom_xpos[g]
                )
        self.object_vertices = torch.tensor(
            np.concatenate(vertices), device=device, dtype=torch.float32
        )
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
        if backend == "warp":
            import warp as wp
            self.wrist_target = torch.empty(num_envs, 7, device=device)
            self.wrist_target_wp = wp.from_torch(self.wrist_target)

    def _warp_substeps(self, capturing=False):
        import warp as wp
        from .control import wrist_pd
        for _ in range(self.substeps):
            wp.launch(wrist_pd, dim=self.n,
                      inputs=[self.sim.wp_data.qpos, self.sim.wp_data.qvel,
                              self.wrist_target_wp, wp.from_torch(self.d.xfrc_applied), self.root],
                      device=str(self.device))
            if capturing:
                import mujoco_warp
                mujoco_warp.step(self.sim.wp_model, self.sim.wp_data)
            else:
                self.sim.step()
            self.contacts.collect()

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
        p, q, j = st.action_targets(before, actions, smooth=self.smooth_actions)
        return self.step_targets(torch.cat((p, q, j), -1), actions)

    def step_targets(self, targets, action_memory=None):
        """Execute explicit world-frame wrist pose and six drive qpos targets.

        This is the shared endpoint-policy path: both learned WM predictions and
        real simulation receive the exact same adapter output and PD targets.
        """
        before = self.state()
        p, q, j = targets[..., :3], targets[..., 3:7], targets[..., 7:13]
        if action_memory is None:
            action_memory = torch.zeros(self.n, 12, device=self.device, dtype=before.dtype)
        self._set_fingers(j)
        self.contacts.clear()
        bad_warning = mujoco.mjtWarning.mjWARN_BADQACC
        warning_before = (
            [d.warning[bad_warning].number for d in self.datas]
            if self.backend == "native"
            else None
        )
        if self.backend == "warp":
            import warp as wp
            self.wrist_target.copy_(torch.cat((p, q), -1))
            if self.capture_control:
                if self.control_graph is None:
                    from . import control
                    wp.load_module(module=control, device=str(self.device))
                    wp.load_module(module="handmimic.envs.contacts", device=str(self.device))
                    with wp.ScopedCapture(device=str(self.device)) as capture:
                        self._warp_substeps(capturing=True)
                    self.control_graph = capture.graph
                wp.capture_launch(self.control_graph)
                self.contacts.steps = self.substeps
            else:
                self._warp_substeps()
        for _ in range(self.substeps if self.backend == "native" else 0):
            self._before_substep()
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
            self._after_substep()
        self.memory = torch.cat((p, q, j, action_memory.clamp(-1, 1)), -1).detach()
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
        info = self.contacts.read()
        info.update(valid=valid, targets=targets, clearance=self.clearance(after))
        return after, info

    def _before_substep(self):
        """Optional task-specific force/constraint hook; legacy scenes need none."""

    def _after_substep(self):
        """Optional substep contact logging hook."""

    def clearance(self, states):
        q = states[:, st.OQ][:, None, :]
        points = apply(
            q.expand(-1, len(self.object_vertices), -1),
            self.object_vertices[None].expand(len(states), -1, -1),
        )
        return (points[..., 2] + states[:, st.OP][:, 2, None]).amin(-1) - self.context[
            : len(states), 18
        ]

    def snapshot(self, ids=None):
        """Dynamic reset differs from stationary reference reset; no velocity is discarded."""
        ids = torch.arange(self.n, device=self.device) if ids is None else ids
        fields = ("qpos", "qvel", "ctrl", "qacc_warmstart", "qfrc_applied", "xfrc_applied")
        if self.backend == "warp":
            out = {k: getattr(self.d, k)[ids].clone() for k in fields}
        else:
            out = {
                k: torch.tensor(
                    np.stack([getattr(self.datas[i], k).copy() for i in ids.tolist()]),
                    device=self.device,
                    dtype=torch.float32,
                )
                for k in fields
            }
        out["memory"] = self.memory[ids].clone()
        return out

    def restore(self, snapshot, ids=None):
        ids = torch.arange(self.n, device=self.device) if ids is None else ids
        if len(snapshot["qpos"]) != len(ids):
            raise ValueError("snapshot batch does not match reset ids")
        if self.backend == "warp":
            self.d.qpos[ids] = snapshot["qpos"].to(self.device)
            self.d.qvel[ids] = snapshot["qvel"].to(self.device)
            self.sim.forward()
            for k in ("ctrl", "qacc_warmstart", "qfrc_applied", "xfrc_applied"):
                getattr(self.d, k)[ids] = snapshot[k].to(self.device)
        else:
            for j, i in enumerate(ids.tolist()):
                d = self.datas[i]
                mujoco.mj_resetData(self.model, d)
                d.qpos[:] = snapshot["qpos"][j].cpu().numpy()
                d.qvel[:] = snapshot["qvel"][j].cpu().numpy()
                mujoco.mj_forward(self.model, d)
                for k in ("ctrl", "qacc_warmstart", "qfrc_applied", "xfrc_applied"):
                    getattr(d, k)[:] = snapshot[k][j].cpu().numpy()
        self.memory[ids] = snapshot["memory"].to(self.device)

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
