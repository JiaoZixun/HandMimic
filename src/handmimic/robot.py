"""Inspire right-hand joint map, differentiable FK, and MJCF scene generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import torch
from .rotations import exp, mul, normalize, matrix

HAND_URDF = (
    Path(__file__).resolve().parents[2] / "assets/robots/inspire_hand/inspire_hand_right.urdf"
)
DRIVE_JOINTS = (
    "thumb_proximal_yaw_joint",
    "thumb_proximal_pitch_joint",
    "index_proximal_joint",
    "middle_proximal_joint",
    "ring_proximal_joint",
    "pinky_proximal_joint",
)
MIMIC = {
    "thumb_intermediate_joint": ("thumb_proximal_pitch_joint", 1.334, 0.0),
    "thumb_distal_joint": ("thumb_proximal_pitch_joint", 0.667, 0.0),
    **{
        f"{f}_intermediate_joint": (f"{f}_proximal_joint", 1.06399, -0.04545)
        for f in ("index", "middle", "ring", "pinky")
    },
}
TIP_LINKS = ("thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip")
JOINT_NAMES = (
    "thumb_proximal_yaw_joint",
    "thumb_proximal_pitch_joint",
    "thumb_intermediate_joint",
    "thumb_distal_joint",
    "index_proximal_joint",
    "index_intermediate_joint",
    "middle_proximal_joint",
    "middle_intermediate_joint",
    "ring_proximal_joint",
    "ring_intermediate_joint",
    "pinky_proximal_joint",
    "pinky_intermediate_joint",
)
DRIVE_INDICES = tuple(JOINT_NAMES.index(n) for n in DRIVE_JOINTS)


def _xyz(text, default=(0.0, 0.0, 0.0)):
    return np.asarray([float(x) for x in (text.split() if text else default)], dtype=np.float64)


def _quat_from_rpy(rpy):
    roll, pitch, yaw = rpy / 2
    cr, sr, cp, sp, cy, sy = (
        np.cos(roll),
        np.sin(roll),
        np.cos(pitch),
        np.sin(pitch),
        np.cos(yaw),
        np.sin(yaw),
    )
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


@dataclass
class Joint:
    name: str
    parent: str
    child: str
    kind: str
    xyz: np.ndarray
    quat: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


class InspireKinematics:
    """URDF-derived torch FK in the floating base frame; mimic coordinates are expanded."""

    def __init__(self, urdf_path=HAND_URDF):
        root = ET.parse(urdf_path).getroot()
        self.joints: list[Joint] = []
        links = {el.attrib["name"] for el in root.findall("link")}
        for j in root.findall("joint"):
            origin = j.find("origin")
            lim = j.find("limit")
            self.joints.append(
                Joint(
                    j.attrib["name"],
                    j.find("parent").attrib["link"],
                    j.find("child").attrib["link"],
                    j.attrib["type"],
                    _xyz(origin.attrib.get("xyz") if origin is not None else None),
                    _quat_from_rpy(_xyz(origin.attrib.get("rpy") if origin is not None else None)),
                    _xyz(j.find("axis").attrib.get("xyz") if j.find("axis") is not None else None),
                    float(lim.attrib.get("lower", 0)) if lim is not None else 0.0,
                    float(lim.attrib.get("upper", 0)) if lim is not None else 0.0,
                )
            )
        self.links = links
        self.children = {j.parent: j for j in self.joints}
        if set(DRIVE_JOINTS) - {j.name for j in self.joints}:
            raise ValueError("Inspire URDF is missing expected drive joints")

    def expand(self, drive_q):
        """Expand the six commanded positions into all 12 physical revolute coordinates."""
        by_name = {name: drive_q[..., i] for i, name in enumerate(DRIVE_JOINTS)}
        for name, (source, scale, offset) in MIMIC.items():
            by_name[name] = by_name[source] * scale + offset
        return by_name

    def link_poses(self, base_pos, base_quat, drive_q):
        """All URDF link poses; base is the simulator free-joint frame."""
        shape = base_pos.shape[:-1]
        device, dtype = base_pos.device, base_pos.dtype
        if not hasattr(self, "_joint_tensors"):
            self._joint_tensors = {}
        key = (str(device), dtype)
        if key not in self._joint_tensors:
            self._joint_tensors[key] = [
                (
                    torch.as_tensor(j.xyz, device=device, dtype=dtype),
                    torch.as_tensor(j.quat, device=device, dtype=dtype),
                    torch.as_tensor(j.axis, device=device, dtype=dtype),
                )
                for j in self.joints
            ]
        poses = {"base": (base_pos, normalize(base_quat))}
        qmap = (
            self.expand(drive_q)
            if drive_q.shape[-1] == 6
            else {name: drive_q[..., i] for i, name in enumerate(JOINT_NAMES)}
        )
        for joint, (trans, oq, axis) in zip(self.joints, self._joint_tensors[key]):
            p0, q0 = poses[joint.parent]
            trans, oq = trans.expand(*shape, 3), oq.expand(*shape, 4)
            p = p0 + torch.matmul(matrix(q0), trans.unsqueeze(-1)).squeeze(-1)
            q = normalize(mul(q0, oq))
            if joint.kind == "revolute":
                angle = qmap.get(joint.name, torch.zeros(shape, device=device, dtype=dtype))
                axis = axis.expand(*shape, 3)
                q = normalize(mul(q, exp(axis * angle.unsqueeze(-1))))
            poses[joint.child] = (p, q)
        return poses

    def fingertip_positions(self, base_pos, base_quat, drive_q):
        poses = self.link_poses(base_pos, base_quat, drive_q)
        return torch.stack([poses[name][0] for name in TIP_LINKS], dim=-2)

    def palm_pose(self, base_pos, base_quat, drive_q):
        """Palm = hand_base_link collision-box center, axes from the actual URDF.

        Palm local x is the closing normal; -y runs toward the finger roots,
        z is lateral. This includes base_joint's rotation (not an identity guess).
        """
        from .rotations import apply

        joint = next(j for j in self.joints if j.child == "hand_base_link")
        xyz = torch.as_tensor(joint.xyz, device=base_pos.device, dtype=base_pos.dtype).expand_as(
            base_pos
        )
        quat = torch.as_tensor(joint.quat, device=base_pos.device, dtype=base_pos.dtype).expand_as(
            base_quat
        )
        p = base_pos + apply(base_quat, xyz)
        q = normalize(mul(base_quat, quat))
        return p + apply(q, p.new_tensor([-0.0032, -0.1081, 0]).expand_as(p)), q

    def collision_samples(self, base_pos, base_quat, drive_q):
        """URDF collision-surface probes, grouped thumb..pinky,palm.

        Cache local geometry once. These are differentiable proximity candidates,
        not a replacement for the simulator's collision geometry or force labels.
        """
        from .rotations import apply

        if not hasattr(self, "_probes"):
            import trimesh

            root = ET.parse(HAND_URDF).getroot()
            probes = []
            for link in root.findall("link"):
                name = link.attrib["name"]
                group = next(
                    (
                        i
                        for i, f in enumerate(("thumb", "index", "middle", "ring", "pinky"))
                        if name.startswith(f)
                    ),
                    5,
                )
                for col in link.findall("collision"):
                    geo, origin = col.find("geometry"), col.find("origin")
                    mesh = geo.find("mesh")
                    if mesh is not None:
                        v = np.asarray(
                            trimesh.load(
                                HAND_URDF.parent / mesh.attrib["filename"],
                                force="mesh",
                                process=False,
                            ).vertices
                        )
                    elif geo.find("box") is not None:
                        size = _xyz(geo.find("box").attrib["size"]) / 2
                        v = (
                            np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
                            * size
                        )
                    elif geo.find("cylinder") is not None:
                        cyl = geo.find("cylinder")
                        rad, half = float(cyl.attrib["radius"]), float(cyl.attrib["length"]) / 2
                        v = np.array(
                            [
                                [rad * np.cos(t), rad * np.sin(t), z]
                                for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)
                                for z in (-half, half)
                            ]
                        )
                    else:
                        continue
                    # Deterministic extremal surface probes + center of each face.
                    lo, hi = v.min(0), v.max(0)
                    center = (lo + hi) / 2
                    pts = [v[np.argmin(v[:, i])] for i in range(3)]
                    pts += [v[np.argmax(v[:, i])] for i in range(3)]
                    pts += [
                        center + np.eye(3)[i] * sign * (hi[i] - lo[i]) / 2
                        for i in range(3)
                        for sign in (-1, 1)
                    ]
                    pts = np.asarray(pts)
                    if origin is not None:
                        oq = torch.tensor(_quat_from_rpy(_xyz(origin.attrib.get("rpy"))))
                        pts = pts @ matrix(oq).numpy().T + _xyz(origin.attrib.get("xyz"))
                    probes.append((name, group, pts.astype(np.float32)))
            self._probes = probes
        poses = self.link_poses(base_pos, base_quat, drive_q)
        points, groups = [], []
        for name, group, pts in self._probes:
            p, q = poses[name]
            local = torch.as_tensor(pts, device=p.device, dtype=p.dtype)
            points.append(
                p[..., None, :]
                + apply(
                    q[..., None, :].expand(*p.shape[:-1], len(pts), 4),
                    local.expand(*p.shape[:-1], len(pts), 3),
                )
            )
            groups.extend([group] * len(pts))
        return torch.cat(points, -2), torch.tensor(groups, device=base_pos.device)

    def enclosure_calibration(self):
        """Reachable palm-space region from open/half/closed tip FK; auditable in cache."""
        from .rotations import apply, conj

        upper = torch.tensor([1.308, 0.5997, 1.47, 1.47, 1.47, 1.47])
        p, q = torch.zeros(3, 3), torch.tensor([[1.0, 0, 0, 0]]).expand(3, -1)
        drive = torch.tensor([0.0, 0.5, 1.0])[:, None] * upper
        tips = self.fingertip_positions(p, q, drive)
        pp, pq = self.palm_pose(p, q, drive)
        local = apply(conj(pq)[:, None, :].expand(-1, 5, -1), tips - pp[:, None, :])
        # The grasp center lies between the opposing thumb and non-thumb tips.
        centers = (local[:, 0] + local[:, 1:].mean(1)) / 2
        center = centers[:2].mean(0)
        extent = (local[:2].amax((0, 1)) - local[:2].amin((0, 1))) / 2
        return dict(
            tips=local.numpy(), center=center.numpy(), half_extent=extent.clamp_min(0.018).numpy()
        )


def build_scene_xml(
    object_mesh: str | Path,
    object_scale=1.0,
    table_height=0.0,
    object_mass=0.15,
    output: str | Path | None = None,
):
    """Convert Inspire URDF links into MJCF and add free wrist, object and table."""
    meshes = [
        Path(x).resolve()
        for x in (object_mesh if isinstance(object_mesh, (list, tuple)) else [object_mesh])
    ]
    urdf = ET.parse(HAND_URDF).getroot()
    links = {x.attrib["name"]: x for x in urdf.findall("link")}
    joint_by_parent = {}
    joint_by_name = {}
    for j in urdf.findall("joint"):
        joint_by_parent.setdefault(j.find("parent").attrib["link"], []).append(j)
        joint_by_name[j.attrib["name"]] = j

    mj = ET.Element("mujoco", model="handmimic_inspire")
    ET.SubElement(
        mj, "compiler", angle="radian", meshdir=str(HAND_URDF.parent), balanceinertia="true"
    )
    ET.SubElement(
        mj,
        "option",
        timestep="0.002",
        integrator="implicitfast",
        gravity="0 0 -9.81",
        iterations="50",
        cone="elliptic",
    )
    ET.SubElement(mj, "size", njmax="4000", nconmax="1000")
    assets = ET.SubElement(mj, "asset")
    for i, mesh in enumerate(meshes):
        ET.SubElement(
            assets,
            "mesh",
            name=f"object_mesh_{i}",
            file=str(mesh),
            scale=f"{object_scale} {object_scale} {object_scale}",
        )
    world = ET.SubElement(mj, "worldbody")
    ET.SubElement(
        world,
        "geom",
        name="table",
        type="box",
        pos=f"0 0 {table_height - 0.025}",
        size="0.5 0.5 0.025",
        friction="1.0 0.01 0.001",
        contype="4",
        conaffinity="3",
        rgba="0.45 0.48 0.5 1",
    )
    base = ET.SubElement(world, "body", name="base", pos="0 0 0.22")
    # Virtual arm inertia stabilizes the finite, explicitly evaluated wrist PD.
    # It is shared by both backends and learned from replay by the WM.
    ET.SubElement(base, "joint", name="wrist_free", type="free", armature="0.01", damping="0.01")

    # MuJoCo nested bodies follow the URDF tree. The six dependent joints use
    # explicit equality constraints because the URDF mimic tags are not dynamics.

    def add_link(parent_body, link_name):
        parent_body.set("gravcomp", "1")
        link = links[link_name]
        inertial = link.find("inertial")
        if inertial is not None:
            mass = float(inertial.find("mass").attrib["value"])
            i = inertial.find("inertia").attrib
            ip = inertial.find("origin")
            body_pos = "0 0 0"
            body = parent_body
            if ip is not None:
                body_pos = ip.attrib.get("xyz", "0 0 0")
            ET.SubElement(
                body,
                "inertial",
                pos=body_pos,
                mass=str(mass),
                fullinertia=f"{i['ixx']} {i['iyy']} {i['izz']} {i.get('ixy', 0)} {i.get('ixz', 0)} {i.get('iyz', 0)}",
            )
        else:
            body = parent_body
        for ci, col in enumerate(link.findall("collision")):
            geo = col.find("geometry")
            if geo is None:
                continue
            attrs = {}
            mesh = geo.find("mesh")
            box = geo.find("box")
            sphere = geo.find("sphere")
            cyl = geo.find("cylinder")
            if mesh is not None:
                source = (HAND_URDF.parent / mesh.attrib["filename"]).resolve()
                key = f"hand_{source.stem}"
                if assets.find(f"mesh[@name='{key}']") is None:
                    ET.SubElement(assets, "mesh", name=key, file=str(source))
                attrs = {"type": "mesh", "mesh": key}
            elif box is not None:
                attrs = {
                    "type": "box",
                    "size": " ".join(str(float(v) / 2) for v in box.attrib["size"].split()),
                }
            elif sphere is not None:
                attrs = {"type": "sphere", "size": sphere.attrib["radius"]}
            elif cyl is not None:
                attrs = {
                    "type": "cylinder",
                    "size": f"{float(cyl.attrib['radius'])} {float(cyl.attrib['length']) / 2}",
                }
            origin = col.find("origin")
            if origin is not None:
                attrs["pos"] = origin.attrib.get("xyz", "0 0 0")
                rpy = _xyz(origin.attrib.get("rpy"))
                if np.linalg.norm(rpy) > 1e-9:
                    attrs["quat"] = " ".join(map(str, _quat_from_rpy(rpy)))
            attrs.update(
                name=f"{link_name}_collision_{ci}",
                contype="1",
                conaffinity="6",
                friction="1.0 0.01 0.001",
            )
            ET.SubElement(body, "geom", attrs)
        for joint in joint_by_parent.get(link_name, []):
            child = joint.find("child").attrib["link"]
            origin = joint.find("origin")
            pos = origin.attrib.get("xyz", "0 0 0") if origin is not None else "0 0 0"
            rpy = _xyz(origin.attrib.get("rpy") if origin is not None else None)
            attrs = {"name": child, "pos": pos}
            if np.linalg.norm(rpy) > 1e-9:
                attrs["quat"] = " ".join(map(str, _quat_from_rpy(rpy)))
            child_body = ET.SubElement(body, "body", attrs)
            if joint.attrib["type"] == "revolute":
                axis = joint.find("axis").attrib.get("xyz", "0 0 1")
                lim = joint.find("limit")
                qattrs = {
                    "name": joint.attrib["name"],
                    "type": "hinge",
                    "axis": axis,
                    "damping": "0.01",
                    "armature": "0.005",
                }
                if lim is not None:
                    qattrs.update(
                        limited="true", range=f"{lim.attrib['lower']} {lim.attrib['upper']}"
                    )
                ET.SubElement(child_body, "joint", qattrs)
            add_link(child_body, child)

    # URDF base is massless and has one fixed transform to the hand base. Include it
    # below a free body so the retargeter and simulator share the URDF root convention.
    for j in joint_by_parent.get("base", []):
        child = j.find("child").attrib["link"]
        origin = j.find("origin")
        attrs = {
            "name": child,
            "pos": origin.attrib.get("xyz", "0 0 0") if origin is not None else "0 0 0",
        }
        if origin is not None and np.linalg.norm(_xyz(origin.attrib.get("rpy"))) > 1e-9:
            attrs["quat"] = " ".join(map(str, _quat_from_rpy(_xyz(origin.attrib["rpy"]))))
        b = ET.SubElement(base, "body", attrs)
        add_link(b, child)

    obj = ET.SubElement(world, "body", name="object", pos="0 0 0.1")
    ET.SubElement(obj, "freejoint", name="object_free")
    for i in range(len(meshes)):
        ET.SubElement(
            obj,
            "geom",
            name=f"object_collision_{i}",
            type="mesh",
            mesh=f"object_mesh_{i}",
            mass=str(object_mass / len(meshes)),
            friction="0.8 0.01 0.001",
            contype="2",
            conaffinity="5",
        )
    actuator = ET.SubElement(mj, "actuator")
    for name in DRIVE_JOINTS:
        joint = joint_by_name[name]
        lim = joint.find("limit")
        rg = f"{lim.attrib['lower']} {lim.attrib['upper']}" if lim is not None else "-1.57 1.57"
        ET.SubElement(
            actuator,
            "position",
            name=f"{name}_position",
            joint=name,
            kp="8",
            kv="0.15",
            ctrlrange=rg,
            forcerange="-1 1",
        )
    equality = ET.SubElement(mj, "equality")
    for name, (source, scale, offset) in MIMIC.items():
        ET.SubElement(
            equality,
            "joint",
            name=f"mimic_{name}",
            joint1=name,
            joint2=source,
            polycoef=f"{offset} {scale} 0 0 0",
            solref="0.002 1",
            solimp="0.95 0.99 0.001",
        )
    if output is None:
        import tempfile
        import os

        fd, name = tempfile.mkstemp(suffix=".xml")
        os.close(fd)
        output = Path(name)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(mj).write(output, encoding="unicode", xml_declaration=True)
    return output
