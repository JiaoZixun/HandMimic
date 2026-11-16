"""A mocap weld for A; continuous bounded external assistance for B."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

from ..envs.physics import HandObjectEnv
from ..models import state as st
from ..rotations import apply, conj, log, mul


def constrained_model(scene):
    root = ET.parse(scene).getroot()
    # Historical scenes disabled hand-hand contacts. Enable them for this task;
    # MuJoCo still filters same-body and parent/child pairs.
    hand = root.find("worldbody/body[@name='base']")
    for geom in hand.iter("geom"):
        geom.set("conaffinity", str(int(geom.get("conaffinity", "6")) | 1))
    # Resolve relative assets before compiling the in-memory XML.
    compiler = root.find("compiler")
    base = Path(scene).resolve().parent
    meshdir = Path(compiler.attrib.get("meshdir", "."))
    if not meshdir.is_absolute():
        compiler.set("meshdir", str(base / meshdir))
    ET.SubElement(root.find("worldbody"), "body", name="contact_anchor", mocap="true")
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    ET.SubElement(
        equality,
        "weld",
        name="stage_a_fixed",
        body1="contact_anchor",
        body2="object",
        relpose="0 0 0 1 0 0 0",
        active="false",
        solref="0.002 1",
        solimp="0.999 0.999 0.001",
    )
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def assistance_wrench(state, anchor, strength, cfg):
    force = (
        cfg.assistance_stiffness * (anchor[:, :3] - state[:, st.OP])
        - cfg.assistance_damping * state[:, st.OV]
    )
    torque_b = (
        0.1 * cfg.assistance_stiffness * log(mul(conj(state[:, st.OQ]), anchor[:, 3:]))
        - 0.1 * cfg.assistance_damping * state[:, st.OW]
    )
    torque = apply(state[:, st.OQ], torque_b)

    def cap(value, maximum):
        return value * (maximum / value.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1)

    return (
        torch.cat(
            (cap(force, cfg.assistance_force_limit), cap(torque, cfg.assistance_torque_limit)), -1
        )
        * strength[:, None]
    )


class TwoStageEnv(HandObjectEnv):
    def __init__(self, scene, cfg, num_envs=None, regions=True):
        super().__init__(
            scene,
            num_envs or cfg.num_envs,
            cfg.backend,
            cfg.device,
            cfg.dt,
            cfg.substeps,
            capture_control=False,
            model=constrained_model(scene),
        )
        self.cfg = cfg
        self.weld = self.model.equality("stage_a_fixed").id
        self.anchor_id = int(self.model.body_mocapid[self.model.body("contact_anchor").id])
        self.fixed = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self.strength = torch.zeros(self.n, device=self.device)
        self.anchor = st.initial_state(self.n, self.device)[:, 37:44].clone()
        self.assistance = torch.zeros(self.n, 6, device=self.device)
        self.work = torch.zeros(self.n, device=self.device)
        self.region_reader = None
        if regions:
            from .region_contacts import RegionContacts

            self.region_reader = RegionContacts(self, Path(cfg.cache) / "surface_inspire.npz")

    def set_mode(self, fixed, anchor=None, strength=None, ids=None):
        ids = torch.arange(self.n, device=self.device) if ids is None else ids
        self.fixed[ids] = torch.as_tensor(fixed, device=self.device, dtype=torch.bool).clone()
        if anchor is not None:
            self.anchor[ids] = torch.as_tensor(
                anchor, device=self.device, dtype=self.anchor.dtype
            ).clone()
        self.strength[ids] = (
            0
            if strength is None
            else torch.as_tensor(strength, device=self.device, dtype=self.strength.dtype).clone()
        )
        if self.backend == "warp":
            self.d.eq_active[ids, self.weld] = self.fixed[ids]
            self.d.mocap_pos[ids, self.anchor_id] = self.anchor[ids, :3]
            self.d.mocap_quat[ids, self.anchor_id] = self.anchor[ids, 3:]
        else:
            for i in ids.tolist():
                self.datas[i].eq_active[self.weld] = bool(self.fixed[i])
                self.datas[i].mocap_pos[self.anchor_id] = self.anchor[i, :3].cpu().numpy()
                self.datas[i].mocap_quat[self.anchor_id] = self.anchor[i, 3:].cpu().numpy()

    def _before_substep(self):
        s = self.state()
        self.assistance = assistance_wrench(s, self.anchor, self.strength * (~self.fixed), self.cfg)
        power = (self.assistance[:, :3] * s[:, st.OV]).sum(-1) + (
            self.assistance[:, 3:] * apply(s[:, st.OQ], s[:, st.OW])
        ).sum(-1)
        self.work += power * (self.dt / self.substeps)
        if self.backend == "warp":
            self.d.xfrc_applied[:, self.obj] = self.assistance
        else:
            for i, d in enumerate(self.datas):
                d.xfrc_applied[self.obj] = self.assistance[i].cpu().numpy()

    def _after_substep(self):
        if self.region_reader is not None:
            self.region_reader.collect()

    def _warp_substeps(self, capturing=False):
        import warp as wp
        from ..envs.control import wrist_pd

        for _ in range(self.substeps):
            self._before_substep()
            wp.launch(
                wrist_pd,
                dim=self.n,
                inputs=[
                    self.sim.wp_data.qpos,
                    self.sim.wp_data.qvel,
                    self.wrist_target_wp,
                    wp.from_torch(self.d.xfrc_applied),
                    self.root,
                ],
                device=str(self.device),
            )
            self.sim.step()
            self.contacts.collect()
            self._after_substep()

    def step_targets(self, targets, action_memory=None):
        self.work.zero_()
        if self.region_reader is not None:
            self.region_reader.clear()
        after, info = super().step_targets(targets, action_memory)
        info.update(
            assistance_strength=self.strength.clone(),
            assistance_wrench=self.assistance.clone(),
            assistance_work=self.work.clone(),
            object_fixed=self.fixed.clone(),
            dt=self.dt,
        )
        if self.region_reader is not None:
            info.update(self.region_reader.read())
        return after, info

    def snapshot(self, ids=None):
        ids = torch.arange(self.n, device=self.device) if ids is None else ids
        snap = super().snapshot(ids)
        for key in ("fixed", "strength", "anchor"):
            snap[f"stage_{key}"] = getattr(self, key)[ids].clone()
        for key in ("eq_active", "mocap_pos", "mocap_quat", "time"):
            if self.backend == "warp":
                snap[key] = getattr(self.d, key)[ids].clone()
            else:
                snap[key] = torch.as_tensor(
                    np.stack(
                        [np.array(getattr(self.datas[i], key), copy=True) for i in ids.tolist()]
                    ),
                    device=self.device,
                )
        return snap

    def restore(self, snapshot, ids=None):
        ids = torch.arange(self.n, device=self.device) if ids is None else ids
        super().restore(snapshot, ids)
        self.set_mode(
            snapshot["stage_fixed"].to(self.device),
            snapshot["stage_anchor"].to(self.device),
            snapshot["stage_strength"].to(self.device),
            ids,
        )
        for key in ("eq_active", "mocap_pos", "mocap_quat", "time"):
            if self.backend == "warp":
                getattr(self.d, key)[ids] = snapshot[key].to(self.device)
            else:
                for j, i in enumerate(ids.tolist()):
                    value = snapshot[key][j].cpu().numpy()
                    if key == "time":
                        self.datas[i].time = float(value)
                    else:
                        getattr(self.datas[i], key)[:] = value
        if self.backend == "warp":
            self.sim.forward()
        else:
            for i in ids.tolist():
                mujoco.mj_forward(self.model, self.datas[i])
