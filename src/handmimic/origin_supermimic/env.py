"""Pure hand tracking physics; no object, task state machine, or contact statistics."""

from pathlib import Path
import copy
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
import torch
from ..robot import JOINT_NAMES, DRIVE_JOINTS
from ..rotations import apply, conj, exp, log, mul
from .core import ACTION_SCALE, WRIST_Q0, XI_DIM, tensor


def make_scene(source, output):
    """Keep the licensed Inspire geometry/table and remove the manipulation object."""
    root = ET.parse(source).getroot()
    world = root.find("worldbody")
    for obj in list(world.findall("body")):
        if obj.get("name") == "object":
            world.remove(obj)
    for asset in list(root.find("asset")):
        if asset.get("name", "").startswith("object_mesh"):
            root.find("asset").remove(asset)
    # The original hand scene disabled hand-hand collision for manipulation;
    # tracking uses normal self/ground collisions, without a collision reward.
    for geom in world.iter("geom"):
        geom.set("contype", "1")
        geom.set("conaffinity", "1")
    for body in world.iter("body"):
        body.set("gravcomp", "0")
    # Remove software position clipping: actuator force limits remain physical.
    for actuator in root.find("actuator"):
        actuator.set("ctrllimited", "false")
    # MJCF fuses fixed palm into base by default. Preserve body ids for COM DR/FK QA.
    root.find("compiler").set("fusestatic", "false")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(output, encoding="unicode", xml_declaration=True)
    return Path(output)


class Environment:
    def __init__(self, cfg, scene, evaluation=False):
        self.cfg, self.n, self.device = cfg, cfg.num_envs, torch.device(cfg.device)
        self.model = mujoco.MjModel.from_xml_path(str(Path(scene).resolve()))
        self.model.opt.timestep = cfg.dt / cfg.substeps
        self.root = self.model.body("base").id
        self.palm = self.model.body("hand_base_link").id
        self.jq = [self.model.jnt_qposadr[self.model.joint(n).id] for n in JOINT_NAMES]
        self.jd = [self.model.jnt_dofadr[self.model.joint(n).id] for n in JOINT_NAMES]
        self.fa = [self.model.actuator(n + "_position").id for n in DRIVE_JOINTS]
        limits = torch.tensor(
            [self.model.jnt_range[self.model.joint(n).id] for n in JOINT_NAMES],
            device=self.device,
            dtype=torch.float32,
        )
        mid, half = limits.mean(-1), 0.45 * (limits[:, 1] - limits[:, 0])
        self.soft_lo, self.soft_hi = mid - half, mid + half
        self.base_com = torch.tensor(
            self.model.body_ipos[self.palm].copy(), device=self.device, dtype=torch.float32
        )
        self.xi = torch.zeros(self.n, XI_DIM, device=self.device)
        self.xi[:, 0] = 1
        if not evaluation:
            # Table A.3 torso COM -> palm COM, startup draw in metres (paper ranges).
            self.xi[:, 13:] = (2 * torch.rand(self.n, 3, device=self.device) - 1) * tensor(
                (0.025, 0.05, 0.05), self.xi
            )
        self.evaluation = evaluation
        self.target = torch.zeros(self.n, 7, device=self.device)
        self.target[:, 3] = 1
        self.graph = None
        if cfg.backend == "warp":
            from mjlab.sim import Simulation, SimulationCfg, MujocoCfg

            self.sim = Simulation(
                self.n,
                SimulationCfg(
                    njmax=1024,
                    nconmax=256,
                    mujoco=MujocoCfg(
                        timestep=cfg.dt / cfg.substeps,
                        iterations=50,
                        ls_iterations=20,
                        cone="elliptic",
                    ),
                ),
                model=self.model,
                device=str(self.device),
            )
            self.sim.expand_model_fields(("geom_friction", "body_ipos"))
            self.d = self.sim.data
            import warp as wp

            self.target_wp = wp.from_torch(self.target)
            self.friction = wp.to_torch(self.sim.wp_model.geom_friction)
            self.com = wp.to_torch(self.sim.wp_model.body_ipos)
            self.com[:, self.palm] = self.base_com + self.xi[:, 13:]
        else:
            self.models = [copy.copy(self.model) for _ in range(self.n)]
            self.datas = [mujoco.MjData(m) for m in self.models]
            for i, m in enumerate(self.models):
                m.body_ipos[self.palm] = (self.base_com + self.xi[i, 13:]).cpu().numpy()

    def state(self):
        if self.cfg.backend == "warp":
            q, v = self.d.qpos, self.d.qvel
        else:
            q = torch.tensor(
                np.stack([d.qpos.copy() for d in self.datas]),
                dtype=torch.float32,
                device=self.device,
            )
            v = torch.tensor(
                np.stack([d.qvel.copy() for d in self.datas]),
                dtype=torch.float32,
                device=self.device,
            )
        return torch.cat((q[:, :7], q[:, self.jq], v[:, :6], v[:, self.jd]), -1).clone()

    def reset(self, states, ids):
        if not len(ids):
            return
        n = len(ids)
        states = states.clone()
        if not self.evaluation:
            self.xi[ids, 0] = 0.3 + 0.9 * torch.rand(n, device=self.device)
            self.xi[ids, 1:13] = 0.01 * (2 * torch.rand(n, 12, device=self.device) - 1)
            # Public tracking reset perturbations (not specified numerically in
            # the paper). No external velocity pushes during an episode.
            noise = 2 * torch.rand(n, 6, device=self.device) - 1
            states[:, :3] += noise[:, :3] * tensor((0.05, 0.05, 0.01), states)
            angles = noise[:, 3:] * tensor((0.1, 0.1, 0.2), states)
            axes = torch.eye(3, device=self.device)
            qr = exp(angles[:, 0:1] * axes[0])
            qp = exp(angles[:, 1:2] * axes[1])
            qy = exp(angles[:, 2:3] * axes[2])
            old_q = states[:, 3:7].clone()
            states[:, 3:7] = mul(mul(mul(qy, qp), qr), old_q)
            velocity_noise = (2 * torch.rand(n, 6, device=self.device) - 1) * tensor(
                (0.5, 0.5, 0.2, 0.52, 0.52, 0.78), states
            )
            states[:, 19:22] += velocity_noise[:, :3]
            states[:, 22:25] = apply(
                conj(states[:, 3:7]), apply(old_q, states[:, 22:25]) + velocity_noise[:, 3:]
            )
            states[:, 7:19] += 0.1 * (2 * torch.rand(n, 12, device=self.device) - 1)
        q = torch.zeros(n, self.model.nq, device=self.device)
        v = torch.zeros(n, self.model.nv, device=self.device)
        q[:, :7] = states[:, :7]
        q[:, self.jq] = states[:, 7:19].clamp(self.soft_lo, self.soft_hi)
        v[:, :6] = states[:, 19:25]
        v[:, self.jd] = states[:, 25:37]  # RSI keeps reference velocity (not stationary reset)
        self.target[ids] = states[:, :7]
        if self.cfg.backend == "warp":
            self.friction[ids, :, 0] = self.xi[ids, 0:1]
            self.d.qpos[ids], self.d.qvel[ids] = q, v
            self.d.qacc_warmstart[ids] = 0
            self.d.ctrl[ids] = 0
            self.d.xfrc_applied[ids] = 0
            self.sim.forward()
            self.d.ctrl[ids[:, None], torch.tensor(self.fa, device=self.device)] = states[:, 7:19][
                :, [0, 1, 4, 6, 8, 10]
            ]
        else:
            for k, i in enumerate(ids.tolist()):
                m, d = self.models[i], self.datas[i]
                m.geom_friction[:, 0] = float(self.xi[i, 0])
                mujoco.mj_resetData(m, d)
                d.qpos[:], d.qvel[:] = q[k].cpu().numpy(), v[k].cpu().numpy()
                d.ctrl[self.fa] = states[k, 7:19][[0, 1, 4, 6, 8, 10]].cpu().numpy()
                mujoco.mj_forward(m, d)

    def _substeps(self):
        import warp as wp
        import mujoco_warp
        from ..envs.control import wrist_pd

        for _ in range(self.cfg.substeps):
            wp.launch(
                wrist_pd,
                dim=self.n,
                inputs=[
                    self.sim.wp_data.qpos,
                    self.sim.wp_data.qvel,
                    self.target_wp,
                    wp.from_torch(self.d.xfrc_applied),
                    self.root,
                ],
                device=str(self.device),
            )
            mujoco_warp.step(self.sim.wp_model, self.sim.wp_data)

    def step(self, executed_action):
        # Absolute PD setpoints q0 + alpha*a, without reference hints or action clipping.
        sp = (
            tensor(WRIST_Q0 + (0.0,) * 6, executed_action)
            + tensor(ACTION_SCALE, executed_action) * executed_action
        )
        self.target.copy_(torch.cat((sp[:, :3], exp(sp[:, 3:6])), -1))
        fingers = sp[:, 6:] - self.xi[:, 1:13][:, [0, 1, 4, 6, 8, 10]]
        if self.cfg.backend == "warp":
            import warp as wp

            self.d.ctrl[:, self.fa] = fingers
            if self.graph is None:
                from ..envs import control

                wp.load_module(module=control, device=str(self.device))
                with wp.ScopedCapture(device=str(self.device)) as capture:
                    self._substeps()
                self.graph = capture.graph
            wp.capture_launch(self.graph)
        else:
            for i, d in enumerate(self.datas):
                d.ctrl[self.fa] = fingers[i].cpu().numpy()
            for _ in range(self.cfg.substeps):
                s = self.state()
                force = (400 * (self.target[:, :3] - s[:, :3]) - 40 * s[:, 19:22]).clamp(-60, 60)
                torque_b = (
                    20 * log(mul(conj(s[:, 3:7]), self.target[:, 3:7])) - s[:, 22:25]
                ).clamp(-4, 4)
                wrench = torch.cat((force, apply(s[:, 3:7], torque_b)), -1)
                for i, (m, d) in enumerate(zip(self.models, self.datas)):
                    d.xfrc_applied[self.root] = wrench[i].cpu().numpy()
                    mujoco.mj_step(m, d)
        s = self.state()
        # A numerical solver failure aborts the run; it is not a made-up task termination.
        if not torch.isfinite(s).all() or s.abs().max() > 1e6:
            raise FloatingPointError(
                "invalid simulator state; original termination cannot label NaNs"
            )
        return s

    def close(self):
        if hasattr(self, "sim"):
            del self.d, self.sim
        if hasattr(self, "datas"):
            self.datas.clear()
