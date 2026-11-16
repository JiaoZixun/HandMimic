"""External robot assets, DexRetargeting and common functional surface coordinates.

Only kinematics are transferred. In particular the Aero URDF does not reproduce
the source MJCF tendons, springs or actuator feasibility.
"""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation

from .functional_contact import (
    CONTACT_SCHEMA, FINGERS, finger_partition, palm_partition, simplify_surface,
    surface_sides, surface_partition,
)
from .retarget import recipe


def transform(points, poses, links):
    selected = poses[links]
    return np.einsum("nij,nj->ni", selected[:, :3, :3], points) + selected[:, :3, 3]


def _numbers(value):
    return " ".join(f"{v:.12g}" for v in np.asarray(value).reshape(-1))


def export_aero(mjcf, output):
    """Export the compiled rigid tree, including recentered visual meshes/sites."""
    import mujoco
    from dex_retargeting.robot_wrapper import RobotWrapper

    output = Path(output).absolute()
    output.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    root = ET.Element("robot", name="aero_kinematic")
    ET.SubElement(root, "link", name="world")
    for body in range(1, model.nbody):
        name = model.body(body).name
        link = ET.SubElement(root, "link", name=name)
        for geom in np.flatnonzero(model.geom_bodyid == body):
            if (model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH
                    or model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            mesh = model.geom_dataid[geom]
            va, vn = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            fa, fn = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
            rotation = Rotation.from_quat(model.geom_quat[geom][[1, 2, 3, 0]]).as_matrix()
            vertices = model.mesh_vert[va:va+vn] @ rotation.T + model.geom_pos[geom]
            path = output / f"visual_{geom}.obj"
            trimesh.Trimesh(vertices, model.mesh_face[fa:fa+fn], process=False).export(path)
            visual = ET.SubElement(link, "visual")
            geometry = ET.SubElement(visual, "geometry")
            ET.SubElement(geometry, "mesh", filename=str(path))
        count = int(model.body_jntnum[body])
        if count > 1:
            raise ValueError("Aero export expects at most one hinge per body")
        jid = model.body_jntadr[body] if count else -1
        if count and (model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE
                      or np.linalg.norm(model.jnt_pos[jid]) > 1e-9
                      or abs(model.qpos0[model.jnt_qposadr[jid]]) > 1e-9):
            raise ValueError("unsupported nonzero Aero hinge origin/reference")
        joint = ET.SubElement(root, "joint", name=model.joint(jid).name if count
                              else f"fixed_{body}", type="revolute" if count else "fixed")
        ET.SubElement(joint, "parent", link=model.body(model.body_parentid[body]).name)
        ET.SubElement(joint, "child", link=name)
        rpy = Rotation.from_quat(model.body_quat[body][[1, 2, 3, 0]]).as_euler("xyz")
        ET.SubElement(joint, "origin", xyz=_numbers(model.body_pos[body]), rpy=_numbers(rpy))
        if count:
            ET.SubElement(joint, "axis", xyz=_numbers(model.jnt_axis[jid]))
            ET.SubElement(joint, "limit", lower=str(model.jnt_range[jid, 0]),
                          upper=str(model.jnt_range[jid, 1]), effort="1", velocity="10")
    for finger, short in zip(FINGERS, ("th", "if", "mf", "rf", "pf"), strict=True):
        sid = model.site(f"{short}_tip").id
        ET.SubElement(root, "link", name=f"{finger}_tip")
        joint = ET.SubElement(root, "joint", name=f"fixed_{finger}_tip", type="fixed")
        ET.SubElement(joint, "parent", link=model.body(model.site_bodyid[sid]).name)
        ET.SubElement(joint, "child", link=f"{finger}_tip")
        ET.SubElement(joint, "origin", xyz=_numbers(model.site_pos[sid]))
    urdf = output / "aero.urdf"
    ET.indent(root)
    ET.ElementTree(root).write(urdf)
    # Compare every original body at neutral and five deterministic random poses.
    robot = RobotWrapper(str(urdf))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(1729)
    errors = []
    for sample in range(6):
        q = np.zeros(robot.dof)
        for i, name in enumerate(robot.dof_joint_names):
            j = model.joint(name).id
            value = rng.uniform(*model.jnt_range[j]) if sample else 0
            q[i] = value
            data.qpos[model.jnt_qposadr[j]] = value
        robot.compute_forward_kinematics(q)
        mujoco.mj_forward(model, data)
        for body in range(1, model.nbody):
            actual = robot.get_link_pose(robot.get_link_index(model.body(body).name))
            errors.append(max(np.abs(actual[:3, 3] - data.xpos[body]).max(),
                              np.abs(actual[:3, :3] - data.xmat[body].reshape(3, 3)).max()))
    if max(errors) > 1e-6:
        raise ValueError(f"Aero FK export mismatch: {max(errors)}")
    return urdf, dict(poses=6, bodies=model.nbody-1, max_fk_element_error=float(max(errors)))


class Morphology:
    def __init__(self, name, spec, config, aero_urdf=None):
        from dex_retargeting.retargeting_config import RetargetingConfig

        self.name, self.spec = name, spec
        external = Path(config["dex_retargeting"])
        if name == "aero":
            cfg = dict(type="position", urdf_path=str(aero_urdf))
        else:
            path = external / "src/dex_retargeting/configs/offline" / spec["config"]
            cfg = yaml.safe_load(path.read_text())["retargeting"]
            cfg["urdf_path"] = str(external / "assets/robots/hands" / cfg["urdf_path"])
        self.urdf = Path(cfg["urdf_path"])
        # Repeat tips for weight two; add middle and MCP targets to orient the palm.
        tips, mids, bases, indices = [], [], [], []
        for finger, chain in spec["chains"].items():
            f = FINGERS.index(finger)
            tips.append(chain[-1])
            mids.append(chain[len(chain)//2])
            bases.append(chain[0])
            indices.append(f)
        cfg.update(add_dummy_free_joint=True, low_pass_alpha=1.0,
                   target_link_names=tips*2 + mids + bases,
                   target_link_human_indices=[4+4*f for f in indices]*2
                   + [2+4*f for f in indices] + [1+4*f for f in indices])
        self.retarget_config = cfg.copy()
        self.seq = RetargetingConfig.from_dict(cfg).build()
        self.robot = self.seq.optimizer.robot
        self.joint_names = list(self.seq.joint_names)
        self.physical_limits = self.robot.joint_limits.copy()
        # DexRetargeting allows 1e-3 bound slack. Intersect mimic-source bounds,
        # then project the solved independent coordinates and reapply the adaptor.
        for joint in ET.parse(self.urdf).getroot().findall("joint"):
            mimic = joint.find("mimic")
            if mimic is None:
                continue
            a = self.joint_names.index(joint.attrib["name"])
            b = self.joint_names.index(mimic.attrib["joint"])
            multiplier = float(mimic.attrib.get("multiplier", 1))
            offset = float(mimic.attrib.get("offset", 0))
            if multiplier:
                lo, hi = np.sort((self.physical_limits[a]-offset)/multiplier)
                self.physical_limits[b, 0] = max(self.physical_limits[b, 0], lo)
                self.physical_limits[b, 1] = min(self.physical_limits[b, 1], hi)
        if np.any(self.physical_limits[:, 0] > self.physical_limits[:, 1]):
            raise ValueError(f"inconsistent mimic limits: {name}")
        self.seq.joint_limits[:] = self.physical_limits[self.seq.optimizer.idx_pin2target]
        self.seq.optimizer.set_joint_limit(self.seq.joint_limits)
        self.link_names = [link.attrib["name"] for link in ET.parse(self.urdf).getroot().findall("link")]
        self.link_ids = [self.robot.get_link_index(n) for n in self.link_names]
        self.neutral = self.poses(np.zeros(self.robot.dof))
        self.base_links = [self.link_names.index(spec["chains"][f][0])
                           for f in ("index", "middle", "ring", "little") if f in spec["chains"]]
        self.wrist = self.neutral[self.link_names.index(spec["wrist"]), :3, 3]
        self.cal = recipe(self.wrist, self.neutral[self.base_links, :3, 3])
        self.target_ids = [self.robot.get_link_index(n) for n in cfg["target_link_names"]]
        self.target_indices = np.asarray(cfg["target_link_human_indices"])
        self.support = np.zeros(18, dtype=bool)
        for f in indices:
            self.support[3*f:3*f+3] = True
        self.support[15:] = True
        self.assets = [str(self.urdf)]
        self._load_surface(config)

    def poses(self, qpos):
        self.robot.compute_forward_kinematics(qpos)
        return np.stack([self.robot.get_link_pose(i).copy() for i in self.link_ids])

    def _partition(self, points, link_name):
        result = np.zeros((len(points), 18), np.float32)
        for f, finger in enumerate(FINGERS):
            chain = self.spec["chains"].get(finger, [])
            extras = self.spec.get("finger_extra", {}).get(finger, [])
            if link_name in chain + extras:
                skeleton = self.neutral[[self.link_names.index(n) for n in chain], :3, 3]
                result[:, 3*f:3*f+3] = finger_partition(points, skeleton)
                return result
        palm_names = [self.spec["palm"], *self.spec.get("palm_extra", [])]
        if link_name in palm_names:
            result[:, 15:] = palm_partition(points, self.wrist,
                                           self.neutral[self.base_links, :3, 3])
        return result

    def _load_surface(self, config):
        meshes, links = [], []
        displays, display_links, display_weights = [], [], []
        root = ET.parse(self.urdf).getroot()
        for link in root.findall("link"):
            name = link.attrib["name"]
            li = self.link_names.index(name)
            for visual in link.findall("visual"):
                geometry = visual.find("geometry")
                mesh_node = geometry.find("mesh")
                if mesh_node is not None:
                    path = Path(mesh_node.attrib["filename"])
                    if not path.is_absolute():
                        path = self.urdf.parent / path
                    self.assets.append(str(path))
                    scene = trimesh.load(path, force="scene", process=False)
                    mesh = scene.to_geometry()
                    mesh.vertices *= np.fromstring(mesh_node.attrib.get("scale", "1 1 1"), sep=" ")
                elif geometry.find("box") is not None:
                    mesh = trimesh.creation.box(np.fromstring(geometry.find("box").attrib["size"], sep=" "))
                elif geometry.find("sphere") is not None:
                    mesh = trimesh.creation.icosphere(subdivisions=2, radius=float(geometry.find("sphere").attrib["radius"]))
                elif geometry.find("cylinder") is not None:
                    node = geometry.find("cylinder")
                    mesh = trimesh.creation.cylinder(radius=float(node.attrib["radius"]), height=float(node.attrib["length"]))
                else:
                    raise ValueError(f"unsupported geometry: {name}")
                origin = visual.find("origin")
                if origin is not None:
                    xyz = np.fromstring(origin.attrib.get("xyz", "0 0 0"), sep=" ")
                    rpy = np.fromstring(origin.attrib.get("rpy", "0 0 0"), sep=" ")
                    mesh.vertices = mesh.vertices @ Rotation.from_euler("xyz", rpy).as_matrix().T + xyz
                # Several assets contain reversed/disconnected visual components.
                trimesh.repair.fix_normals(mesh, multibody=True)
                world = mesh.vertices @ self.neutral[li, :3, :3].T + self.neutral[li, :3, 3]
                weights = self._partition(world, name)
                # Exclude wrist mounts/forearms entirely from contact evidence.
                if not weights.any():
                    continue
                meshes.append(mesh)
                links.append(np.full(len(mesh.vertices), li, np.int32))
                display = simplify_surface(mesh, config["render_voxel_m"])
                displays.append(display)
                display_links.append(np.full(len(display.vertices), li, np.int32))
                wp = display.vertices @ self.neutral[li, :3, :3].T + self.neutral[li, :3, 3]
                display_weights.append(self._partition(wp, name))
        mesh = trimesh.util.concatenate(meshes)
        vertex_links = np.concatenate(links)
        points, faces = trimesh.sample.sample_surface(mesh, config["hand_samples"], seed=config["seed"])
        sample_links = vertex_links[mesh.faces[faces, 0]]
        weights = np.zeros((len(points), 18), np.float32)
        for li in np.unique(sample_links):
            mask = sample_links == li
            wp = points[mask] @ self.neutral[li, :3, :3].T + self.neutral[li, :3, 3]
            weights[mask] = self._partition(wp, self.link_names[li])
        display = trimesh.util.concatenate(displays)
        chains = [self.neutral[[self.link_names.index(n) for n in self.spec["chains"][f]], :3, 3]
                  if f in self.spec["chains"] else None for f in FINGERS]

        def sides(local_points, local_normals, local_links, partition):
            world = transform(local_points, self.neutral, local_links)
            normals = np.einsum("nij,nj->ni", self.neutral[local_links, :3, :3], local_normals)
            return surface_sides(world, normals, self.wrist,
                                 self.neutral[self.base_links, :3, 3], chains, partition)

        display_partition = np.concatenate(display_weights)
        display_normals = np.asarray(display.vertex_normals, np.float32)
        display_links = np.concatenate(display_links)
        display_sides = sides(display.vertices, display_normals, display_links, display_partition)
        sample_normals = np.asarray(mesh.face_normals[faces], np.float32)
        sample_sides = sides(points, sample_normals, sample_links, weights)
        self.surface = dict(vertices=np.asarray(display.vertices, np.float32),
                            faces=np.asarray(display.faces, np.int32),
                            links=display_links, partition=display_partition,
                            normals=display_normals, side_weights=display_sides,
                            surface_partition=surface_partition(display_partition, display_sides),
                            sample_points=points.astype(np.float32), sample_links=sample_links,
                            sample_partition=weights, sample_normals=sample_normals,
                            sample_side_weights=sample_sides,
                            sample_surface_partition=surface_partition(weights, sample_sides),
                            schema_version=CONTACT_SCHEMA, area=float(mesh.area))
        if not np.allclose(weights.sum(-1), 1, atol=1e-5):
            raise ValueError(f"unassigned contact surface on {self.name}")

    def retarget(self, joints):
        self.seq.reset()
        fingers = [FINGERS.index(f) for f in ("index", "middle", "ring", "little")
                   if f in self.spec["chains"]]
        bases = joints[0, [1+4*f for f in fingers]]
        rotation = recipe(joints[0, 0], bases) @ self.cal.T
        translation = bases.mean(0) - rotation @ self.neutral[self.base_links, :3, 3].mean(0)
        initial = np.r_[translation, Rotation.from_matrix(rotation).as_euler("XYZ")]
        names = list(self.seq.optimizer.target_joint_names)
        for k in range(6):
            name = f"dummy_{'xyz'[k % 3]}_{'translation' if k < 3 else 'rotation'}_joint"
            self.seq.last_qpos[names.index(name)] = initial[k]
        qposes, poses, errors, tip_errors, corrections = [], [], [], [], []
        for frame, joint in enumerate(joints):
            for _ in range(5 if frame == 0 else 1):
                qpos = self.seq.retarget(joint[self.target_indices].astype(np.float32))
            corrected = np.clip(qpos, self.physical_limits[:, 0], self.physical_limits[:, 1])
            if self.seq.optimizer.adaptor is not None:
                corrected = self.seq.optimizer.adaptor.forward_qpos(corrected)
            corrections.append(float(np.abs(corrected-qpos).max()))
            qpos = corrected
            self.seq.set_qpos(qpos)
            poses.append(self.poses(qpos))
            target = np.stack([self.robot.get_link_pose(i)[:3, 3] for i in self.target_ids])
            error = np.linalg.norm(target - joint[self.target_indices], axis=-1)
            errors.append(error.mean())
            tip_errors.append(error[:len(self.spec["chains"])].mean())
            qposes.append(qpos.copy())
        qposes = np.asarray(qposes)
        limits = self.robot.joint_limits
        violation = np.maximum(limits[:, 0]-qposes, qposes-limits[:, 1]).clip(0)
        mimic_error = 0.0
        for joint in ET.parse(self.urdf).getroot().findall("joint"):
            mimic = joint.find("mimic")
            if mimic is not None:
                a = self.joint_names.index(joint.attrib["name"])
                b = self.joint_names.index(mimic.attrib["joint"])
                expected = qposes[:, b]*float(mimic.attrib.get("multiplier", 1))+float(mimic.attrib.get("offset", 0))
                mimic_error = max(mimic_error, float(np.abs(qposes[:, a]-expected).max()))
        return dict(qpos=qposes.astype(np.float32), poses=np.asarray(poses, np.float32),
                    target_error_m=np.asarray(errors), tip_error_m=np.asarray(tip_errors),
                    max_limit_violation=float(violation.max()), max_mimic_error=mimic_error,
                    max_bound_projection=float(max(corrections)))
