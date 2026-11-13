#!/usr/bin/env python3
"""Audit original DexYCB MANO/object labels, independently of Inspire retargets.

Run with the repository environment; all generated meshes, trajectories and
reports stay under --out. No Torch/CUDA operation is used by this script.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation, Slerp
import trimesh
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from handmimic.config import Paths  # noqa: E402
from handmimic.data.contact_regions import _finger_masks  # noqa: E402
from handmimic.data.dexycb import YCB, load, sequences  # noqa: E402
from handmimic.data.mano import _ModelUnpickler, _array, decode  # noqa: E402
from handmimic.envs.physics import TABLE_ROLLING, TABLE_TORSION  # noqa: E402
from handmimic.robot import build_scene_xml  # noqa: E402

SOURCE_DT = 1 / 30
PHASES = ("approach", "grasp", "transport")
FINGERS = ("thumb", "index", "middle", "ring", "little")
VARIANTS = (("baseline", 0.8, False), ("friction_1p2", 1.2, False),
            ("soft", 0.8, True))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def first_sustained(mask, count):
    """Beginning of the first run of count samples, or len(mask)."""
    mask = np.asarray(mask, bool)
    if len(mask) < count:
        return len(mask)
    hit = np.flatnonzero(np.convolve(mask.astype(int), np.ones(count, int), "valid") == count)
    return int(hit[0]) if len(hit) else len(mask)


def _fill_missing(values):
    """Nearest valid frame for mocap driving only; source metrics retain NaNs."""
    result = np.asarray(values, dtype=np.float32).copy()
    valid = np.isfinite(result).all(axis=tuple(range(1, result.ndim)))
    if not valid.any():
        raise ValueError("no finite MANO frame")
    if valid.all():
        return result
    indices = np.arange(len(result))
    good = indices[valid]
    nearest = good[np.abs(indices[:, None] - good[None, :]).argmin(axis=1)]
    result[~valid] = result[nearest[~valid]]
    return result


def summary(values):
    x = np.asarray(values, float).ravel()
    x = x[np.isfinite(x)]
    return {"n": len(x), "median": float(np.median(x)) if len(x) else None,
            "p90": float(np.percentile(x, 90)) if len(x) else None,
            "max": float(x.max()) if len(x) else None}


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def write_csv(path, columns):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))


class TriangleDistance:
    """Exact unsigned point/triangle distance with an AABB tree; no rtree needed.

    A nearest-vertex query provides a valid upper bound. Nodes whose box cannot
    beat that bound are pruned. Leaf distances use trimesh's triangle routine.
    """

    def __init__(self, mesh):
        self.triangles = np.asarray(mesh.triangles, float)
        self.vertex_tree = cKDTree(np.asarray(mesh.vertices, float))
        centers = self.triangles.mean(1)

        def build(indices):
            tri = self.triangles[indices]
            lo, hi = tri.min((0, 1)), tri.max((0, 1))
            if len(indices) <= 12:
                return lo, hi, indices, None, None
            axis = int(np.argmax(np.ptp(centers[indices], axis=0)))
            order = indices[np.argsort(centers[indices, axis], kind="stable")]
            middle = len(order) // 2
            return lo, hi, None, build(order[:middle]), build(order[middle:])

        self.tree = build(np.arange(len(self.triangles)))

    def __call__(self, points):
        points = np.asarray(points, float)
        result = np.empty(len(points))
        for start in range(0, len(points), 2048):
            p = points[start:start + 2048]
            best2 = np.square(self.vertex_tree.query(p, workers=1)[0])

            def visit(node, ids):
                lo, hi, faces, left, right = node
                delta = np.maximum(np.maximum(lo - p[ids], p[ids] - hi), 0)
                ids = ids[np.einsum("ij,ij->i", delta, delta) <= best2[ids] + 1e-18]
                if not len(ids):
                    return
                if faces is not None:
                    triangles = self.triangles[faces]
                    q = np.repeat(p[ids], len(faces), axis=0)
                    tri = np.tile(triangles, (len(ids), 1, 1))
                    closest = trimesh.triangles.closest_point(tri, q)
                    d2 = np.square(closest - q).sum(1).reshape(len(ids), len(faces)).min(1)
                    best2[ids] = np.minimum(best2[ids], d2)
                else:
                    visit(left, ids)
                    visit(right, ids)

            visit(self.tree, np.arange(len(p)))
            result[start:start + len(p)] = np.sqrt(np.maximum(best2, 0))
        return result


class Geometry:
    def __init__(self, visual_path, hull_paths):
        self.visual = trimesh.load(visual_path, force="mesh", process=True)
        self.visual_distance = TriangleDistance(self.visual)
        self.hulls = [trimesh.load(p, force="mesh", process=False).convex_hull
                      for p in hull_paths]
        self.equations = [ConvexHull(h.vertices).equations for h in self.hulls]
        self.collision_vertices = np.concatenate([h.vertices for h in self.hulls])

    def penetration(self, points):
        """Min of exact signed distances of convex pieces, restricted to inside.

        Inside a convex polytope, distance to its boundary is the minimum face
        plane distance. min(piece SDF) has the correct union sign but its depth
        is a lower bound on union depth near internal decomposition seams.
        """
        result = np.zeros(len(points))
        for equation in self.equations:
            for start in range(0, len(points), 2048):
                p = points[start:start + 2048]
                plane = (p @ equation[:, :3].T + equation[:, 3]).max(1)
                result[start:start + len(p)] = np.maximum(
                    result[start:start + len(p)], np.maximum(-plane, 0))
        return result


def load_mano_track(paths, name):
    """Reuse load's interval, world transform AND original first-object center."""
    dataset = Path(paths.dataset)
    directory = dataset / name
    raw = load(dataset, name)
    meta = yaml.safe_load((directory / "meta.yml").read_text())
    with np.load(directory / "pose.npz") as data:
        all_mano = np.asarray(data["pose_m"][:, 0], np.float32)
        all_object = np.asarray(data["pose_y"][:, meta["ycb_grasp_ind"]], float)
    lo = raw["source_start"]
    hi = lo + len(raw["obj"])
    mano = all_mano[lo:hi]
    valid = np.isfinite(mano).all(1) & ~np.all(mano == 0, axis=1)
    calibration_path = dataset / "calibration" / f"mano_{meta['mano_calib'][0]}" / "mano.yml"
    calibration = yaml.safe_load(calibration_path.read_text())
    vertices = np.full((len(mano), 778, 3), np.nan, np.float32)
    joints = np.full((len(mano), 21, 3), np.nan, np.float32)
    if valid.any():
        decoded_v, decoded_j = decode(paths.mano_model, "right", mano[valid, :48],
                                      mano[valid, 48:51], np.asarray(calibration["betas"], np.float32))
        vertices[valid], joints[valid] = decoded_v, decoded_j
    world = raw["world_T_camera"]
    first_world_p = world[:3, :3] @ all_object[lo, 4:] + world[:3, 3]
    center = np.r_[first_world_p[:2], 0.0]
    vertices[valid] = vertices[valid] @ world[:3, :3].T + world[:3, 3] - center
    joints[valid] = joints[valid] @ world[:3, :3].T + world[:3, 3] - center
    # Guard the frame convention against accidental camera/world or center bugs.
    recovered = all_object[lo:hi, 4:] @ world[:3, :3].T + world[:3, 3] - center
    np.testing.assert_allclose(recovered, raw["obj"][:, :3, 3], atol=1e-10)
    return dict(**raw, vertices=vertices, mano_joints=joints, source_frames_total=len(all_mano),
                center=center, calibration_path=str(calibration_path),
                source_time=np.arange(lo, hi) * SOURCE_DT)


def kinematics(track, geometry, masks, dominant):
    obj = track["obj"]
    v = track["vertices"]
    frame_valid = np.isfinite(v).all((1, 2))
    distance = np.full(v.shape[:2], np.nan)
    proxy_depth = np.full(v.shape[:2], np.nan)
    # Visual mesh is open, so sign comes from the closed training collision union.
    for frame in np.flatnonzero(frame_valid):
        local = (v[frame] - obj[frame, :3, 3]) @ obj[frame, :3, :3]
        distance[frame] = geometry.visual_distance(local)
        proxy_depth[frame] = geometry.penetration(local)
    inside = proxy_depth > 1e-9
    visual_signed = np.where(inside, -distance, distance)
    depth = np.where(inside, distance, 0) * 1000
    proxy_depth *= 1000
    finger_gap = np.full((len(obj), 5), np.nan)
    tip_gap = np.full((len(obj), 5), np.nan)
    palm_gap = np.full(len(obj), np.nan)
    for frame in np.flatnonzero(frame_valid):
        finger_gap[frame] = [distance[frame, m].min() for m in masks]
        tip_gap[frame] = [distance[frame, dominant == d].min() for d in (15, 3, 6, 12, 9)]
        palm_gap[frame] = distance[frame, dominant == 0].min()
    finger_gap *= 1000
    tip_gap *= 1000
    palm_gap *= 1000
    joint_tips = track["mano_joints"][:, [4, 8, 12, 16, 20]]
    tip_local = np.einsum("tfi,tij->tfj", joint_tips - obj[:, None, :3, 3], obj[:, :3, :3])
    joint_tip_gap = np.full((len(obj), 5), np.nan)
    joint_tip_gap[frame_valid] = geometry.visual_distance(tip_local[frame_valid].reshape(-1, 3)).reshape(-1, 5) * 1000
    n = len(v)
    minimum = np.full(len(obj), np.nan)
    minimum[frame_valid] = distance[frame_valid].min(1) * 1000
    # A vertex deeply inside counts as overlap/contact, even if its unsigned
    # surface distance is large. Otherwise the phase detector misses bad overlap.
    contact_mask = (minimum <= 15) | inside.any(1)
    first_contact = first_sustained(contact_mask, 4)
    first_lift = first_sustained(obj[:, 2, 3] - obj[0, 2, 3] > .025, 4)
    # Keep the three phases ordered; record an inconsistent lift separately.
    lift_before_contact = first_lift < first_contact
    transport = max(first_lift, first_contact)
    phase = np.zeros(n, int)
    phase[first_contact:transport] = 1
    phase[transport:] = 2
    floor = np.min(np.einsum("tij,vj->tvi", obj[:, :3, :3], geometry.visual.vertices)
                   + obj[:, None, :3, 3], axis=1)[:, 2] * 1000
    collision_floor = np.min(np.einsum("tij,vj->tvi", obj[:, :3, :3], geometry.collision_vertices)
                             + obj[:, None, :3, 3], axis=1)[:, 2] * 1000
    # Gaps are unsigned distances, not a proof of opposing normals or load support.
    grasp = (finger_gap[:, 0] <= 5) & (finger_gap[:, 1:] <= 5).any(1)
    pen_p95 = np.array([np.percentile(x[x > 0], 95) if (x > 0).any() else 0 for x in depth])
    depth[~frame_valid] = np.nan
    pen_p95[~frame_valid] = np.nan
    frames = {
        "source_frame": np.arange(track["source_start"], track["source_start"] + n),
        "source_time_s": track["source_time"], "relative_time_s": np.arange(n) * SOURCE_DT,
        "mano_valid": frame_valid, "phase": phase, "penetration_max_mm": np.nanmax(depth, axis=1),
        "penetration_p95_inside_mm": pen_p95, "penetration_p95_all_mm": np.nanpercentile(depth, 95, axis=1),
        "penetrating_vertices": np.where(frame_valid, inside.sum(1), np.nan),
        "collision_proxy_depth_max_mm": np.nanmax(proxy_depth, axis=1),
        "hand_min_gap_mm": minimum, "palm_gap_mm": palm_gap, "thumb_plus_finger_5mm": grasp,
        "hand_table_penetration_mm": np.where(frame_valid, np.maximum(-np.nanmin(v[:, :, 2], axis=1), 0) * 1000, np.nan),
        "hand_table_vertices": np.where(frame_valid[:, None], np.isfinite(v[:, :, 2]) & (v[:, :, 2] < 0), False).sum(1),
        "object_bottom_mm": floor, "object_collision_bottom_mm": collision_floor,
    }
    for i, finger in enumerate(FINGERS):
        frames[f"{finger}_gap_mm"] = finger_gap[:, i]
        frames[f"{finger}_fingertip_skin_gap_mm"] = tip_gap[:, i]
        frames[f"{finger}_tip_joint_gap_mm"] = joint_tip_gap[:, i]
    p = obj[:, :3, 3]
    dp = np.diff(p, axis=0)
    rotations = Rotation.from_matrix(obj[:, :3, :3])
    # Spatial increments share a fixed world frame; no Euler/rotvec unwrap.
    angular_increment = (rotations[1:] * rotations[:-1].inv()).as_rotvec()
    linear_speed = np.linalg.norm(dp, axis=1) / SOURCE_DT
    angular_speed = np.linalg.norm(angular_increment, axis=1) / SOURCE_DT
    linear_acc = np.linalg.norm(np.diff(p, n=2, axis=0), axis=1) / SOURCE_DT**2
    angular_acc = np.linalg.norm(np.diff(angular_increment, axis=0), axis=1) / SOURCE_DT**2
    frames["linear_speed_m_s"] = np.r_[np.nan, linear_speed]
    frames["angular_speed_deg_s"] = np.r_[np.nan, np.degrees(angular_speed)]
    frames["linear_accel_m_s2"] = np.r_[np.nan, linear_acc, np.nan]
    frames["angular_accel_rad_s2"] = np.r_[np.nan, angular_acc, np.nan]
    # Static pre-contact window ends at first sustained >=8mm / >=4deg motion,
    # or lift/contact. No forced first-two-frame static window if contact is early.
    rest_n = max(1, min(5, first_contact))
    rest_p = np.median(p[:rest_n], axis=0)
    rest_rot = rotations[:rest_n].mean()
    moving = (np.linalg.norm(p - rest_p, axis=1) > .008) | ((rotations * rest_rot.inv()).magnitude() > np.deg2rad(4))
    first_move = first_sustained(moving, 3)
    static_end = min(first_contact, first_lift, first_move)
    static_steps = max(0, static_end - 1)
    # Airborne motion while distant from the hand is a candidate tracking error;
    # rolling/sliding, release, momentum and 30Hz sampling are competing causes.
    no_hand = (minimum[:-1] > 10) & (minimum[1:] > 10) & ~inside[:-1].any(1) & ~inside[1:].any(1)
    moved = (np.linalg.norm(dp, axis=1) > .001) | (np.linalg.norm(angular_increment, axis=1) > np.deg2rad(1))
    unexplained = no_hand & moved
    precontact = np.arange(len(dp)) < max(first_contact - 1, 0)
    frames["motion_no_hand_1cm"] = np.r_[False, unexplained]
    frames["no_hand_1cm"] = np.r_[False, no_hand]
    metric = {
        "source_start": track["source_start"], "source_frames": n,
        "excluded_source_frames": track["source_frames_total"] - n,
        "invalid_mano_frames": int((~frame_valid).sum()),
        "duration_s": (n - 1) * SOURCE_DT, "contact_time_s": first_contact * SOURCE_DT if first_contact < n else None,
        "lift_time_s": first_lift * SOURCE_DT if first_lift < n else None,
        "lift_before_contact": lift_before_contact,
        "object_rest_bottom_mm": float(np.median(floor[:min(5, n)])),
        "object_rest_bottom_min_mm": float(floor[:min(5, n)].min()),
        "object_rest_bottom_max_mm": float(floor[:min(5, n)].max()),
        "object_collision_rest_bottom_mm": float(np.median(collision_floor[:min(5, n)])),
        "hand_table_penetration_max_mm": float(np.nanmax(frames["hand_table_penetration_mm"])),
        "static_frames": static_end,
        "static_step_translation_rms_mm": float(np.sqrt(np.mean(np.square(np.linalg.norm(dp[:static_steps], axis=1)))) * 1000) if static_steps else None,
        "static_step_rotation_rms_deg": float(np.degrees(np.sqrt(np.mean(np.square(np.linalg.norm(angular_increment[:static_steps], axis=1)))))) if static_steps else None,
        "linear_accel_peak_m_s2": float(linear_acc.max()) if len(linear_acc) else None,
        "angular_accel_peak_rad_s2": float(angular_acc.max()) if len(angular_acc) else None,
        "linear_accel_gt20_fraction": float(np.mean(linear_acc > 20)) if len(linear_acc) else None,
        "angular_accel_gt200_fraction": float(np.mean(angular_acc > 200)) if len(angular_acc) else None,
        "motion_no_hand_steps": int(unexplained.sum()), "no_hand_steps": int(no_hand.sum()),
        "motion_no_hand_fraction": float(unexplained.mean()),
        "motion_no_hand_conditional_fraction": float(unexplained[no_hand].mean()) if no_hand.any() else None,
        "precontact_motion_no_hand_steps": int((unexplained & precontact).sum()),
        "motion_no_hand_path_mm": float(np.linalg.norm(dp[unexplained], axis=1).sum() * 1000),
        "motion_no_hand_airborne_steps": int((unexplained & (floor[:-1] > 5)).sum()),
        "static_linear_accel_peak_m_s2": float(linear_acc[:max(static_end - 2, 0)].max()) if static_end >= 3 else None,
        "static_angular_accel_peak_rad_s2": float(angular_acc[:max(static_end - 2, 0)].max()) if static_end >= 3 else None,
        "table_fit_rms_mm": track["table_stats"]["rms"] * 1000,
    }
    phase_details = {}
    for index, name in enumerate(PHASES):
        selected = phase == index
        selected_valid = selected & frame_valid
        phase_depth = depth[selected_valid]
        positive = phase_depth[phase_depth > 0]
        phase_details[name] = {
            "frames": int(selected_valid.sum()), "source_frame_range": [int(frames["source_frame"][selected_valid][0]), int(frames["source_frame"][selected_valid][-1] + 1)] if selected_valid.any() else None,
            "penetration_max_mm": float(phase_depth.max()) if len(phase_depth) else None,
            "penetration_p95_inside_mm": float(np.percentile(positive, 95)) if len(positive) else (0. if len(phase_depth) else None),
            "penetration_p95_all_mm": float(np.percentile(phase_depth, 95)) if len(phase_depth) else None,
            "penetrating_vertices_mean": float(inside[selected_valid].sum(1).mean()) if selected_valid.any() else None,
            "penetrating_vertices_max": int(inside[selected_valid].sum(1).max()) if selected_valid.any() else None,
            "grasp_fraction": float(grasp[selected_valid].mean()) if selected_valid.any() else None,
            "fingertip_gap_median_mm": np.nanmedian(tip_gap[selected_valid], axis=0).tolist() if selected_valid.any() else None,
            "palm_gap_median_mm": float(np.nanmedian(palm_gap[selected_valid])) if selected_valid.any() else None,
        }
        for key, value in phase_details[name].items():
            if isinstance(value, (int, float)) or value is None:
                metric[f"{name}_{key}"] = value
    return frames, metric, phase_details, dict(visual_signed_distance_m=visual_signed,
                                               collision_proxy_depth_mm=proxy_depth)


def palm_frames(joints):
    origin = joints[:, 0]
    x = joints[:, 9] - origin
    x /= np.linalg.norm(x, axis=1)[:, None]
    y = joints[:, 5] - joints[:, 17]
    y -= (y * x).sum(1)[:, None] * x
    y /= np.linalg.norm(y, axis=1)[:, None]
    z = np.cross(x, y)
    return origin, np.stack((x, y, z), axis=2)


def bone_frame(a, b, palm_normal):
    z = b - a
    z /= np.linalg.norm(z, axis=1)[:, None]
    x = palm_normal - (palm_normal * z).sum(1)[:, None] * z
    x /= np.linalg.norm(x, axis=1)[:, None]
    return np.stack((x, np.cross(z, x), z), axis=2)


def build_hand_proxy(track, masks, dominant, directory):
    """15 skin-thickness-fitted capsules and a rigid MANO palm convex hull."""
    # The proxy may bridge a short missing MANO segment only for mocap driving;
    # the kinematic CSV keeps those frames invalid and excludes them from stats.
    joints, vertices = _fill_missing(track["mano_joints"]), _fill_missing(track["vertices"])
    palm_p, palm_r = palm_frames(joints)
    local = (vertices[0, dominant == 0] - palm_p[0]) @ palm_r[0]
    palm = trimesh.Trimesh(vertices=local, process=False).convex_hull
    palm_path = directory / "palm.obj"
    palm.export(palm_path)
    positions, matrices, shapes = [palm_p], [palm_r], [("mesh", str(palm_path.resolve()))]
    descriptions = []
    for finger, mask in enumerate(masks):
        indices = [1 + finger * 4 + i for i in range(4)]
        points = vertices[:, mask]
        endpoints = [(joints[:, indices[i]], joints[:, indices[i + 1]]) for i in range(3)]
        # Assign observed finger vertices to their nearest bone segment.
        distances = []
        for a, b in endpoints:
            ab = b - a
            u = np.clip(np.einsum("tvi,ti->tv", points - a[:, None], ab) / np.square(ab).sum(1)[:, None], 0, 1)
            distances.append(np.linalg.norm(points - a[:, None] - u[:, :, None] * ab[:, None], axis=2))
        assigned = np.argmin(distances, axis=0)
        for bone, (a, b) in enumerate(endpoints):
            radial = distances[bone][assigned == bone]
            radius = float(np.clip(np.percentile(radial, 70), .003, .013)) if len(radial) else .006
            length = np.linalg.norm(b - a, axis=1)
            # The tip joint lies on the skin: retract the distal sphere center.
            trim = radius if bone == 2 else 0.
            half_length = max(.001, float(np.median(length) - trim) / 2)
            r = bone_frame(a, b, palm_r[:, :, 2])
            p = (a + b) / 2 - r[:, :, 2] * trim / 2
            positions.append(p)
            matrices.append(r)
            shapes.append(("capsule", radius, half_length))
            descriptions.append(dict(finger=FINGERS[finger], bone=bone,
                                     radius_mm=radius * 1000, half_length_mm=half_length * 1000))
    return dict(position=np.stack(positions, axis=1), rotation=np.stack(matrices, axis=1),
                shapes=shapes, capsule_fit=descriptions, palm_vertices=len(palm.vertices))


def replay_scene(template, proxy, variant, output):
    """Keep robot.py object/table XML intact, replace only the Inspire body."""
    name, friction, soft = variant
    root = ET.parse(template).getroot()
    world = root.find("worldbody")
    world.remove(world.find("body[@name='base']"))
    for tag in ("actuator", "equality"):
        element = root.find(tag)
        if element is not None:
            root.remove(element)
    asset = root.find("asset")
    for element in list(asset):
        if element.attrib.get("name", "").startswith("hand_"):
            asset.remove(element)
    table = world.find("geom[@name='table']")
    # Match HandObjectEnv's runtime table adjustment as well as robot.py geometry.
    table.set("condim", "6")
    table.set("friction", f"1 {TABLE_TORSION} {TABLE_ROLLING}")
    for geom in world.findall("body[@name='object']/geom"):
        geom.set("friction", f"{friction} 0.01 0.001")
    ET.SubElement(asset, "mesh", name="mano_palm_mesh", file=proxy["shapes"][0][1])
    for i, shape in enumerate(proxy["shapes"]):
        body = ET.SubElement(world, "body", name=f"mano_{i}", mocap="true")
        attr = dict(name=f"mano_geom_{i}", contype="1", conaffinity="6",
                    friction=f"{max(1., friction)} 0.01 0.001", rgba="0.85 0.62 0.47 1")
        if shape[0] == "mesh":
            attr.update(type="mesh", mesh="mano_palm_mesh")
        else:
            attr.update(type="capsule", size=f"{shape[1]} {shape[2]}")
        ET.SubElement(body, "geom", **attr)
    # MuJoCo normally takes max(geom friction), so 0.8 object + 1.0 hand means
    # effective sliding friction 1.0. Explicit pairs make the 1.2 variant truly
    # 1.2; baseline intentionally retains the training combination rule.
    if friction != .8 or soft:
        contact = ET.SubElement(root, "contact")
        for obj in world.findall("body[@name='object']/geom"):
            for i in range(len(proxy["shapes"])):
                attrs = dict(geom1=obj.attrib["name"], geom2=f"mano_geom_{i}", condim="3",
                             friction=f"{max(1., friction)} {max(1., friction)} 0.01 0.001 0.001")
                if soft:
                    attrs.update(solref="0.05 1", solimp="0.8 0.95 0.005")
                ET.SubElement(contact, "pair", **attrs)
    ET.ElementTree(root).write(output, encoding="unicode")
    return output


def interpolate_positions(values, times, query):
    lo = np.minimum(np.searchsorted(times, query, side="right") - 1, len(times) - 2)
    lo = np.maximum(lo, 0)
    alpha = ((np.asarray(query) - times[lo]) / (times[lo + 1] - times[lo]))
    return values[lo] * (1 - alpha[..., None, None]) + values[lo + 1] * alpha[..., None, None]


def dynamic_replay(track, proxy, scene, geometry, dt):
    model = mujoco.MjModel.from_xml_path(str(scene))
    model.opt.timestep = dt / 10
    data = mujoco.MjData(model)
    source_t = np.arange(len(track["obj"])) * SOURCE_DT
    times = np.arange(0, source_t[-1] + 1e-9, dt)
    sub_t = np.minimum(np.arange((len(times) - 1) * 10 + 1) * dt / 10, source_t[-1])
    hand_p = interpolate_positions(proxy["position"], source_t, sub_t)
    hand_q = np.stack([Slerp(source_t, Rotation.from_matrix(proxy["rotation"][:, i]))(sub_t).as_quat()[:, [3, 0, 1, 2]]
                       for i in range(len(proxy["shapes"]))], axis=1)
    obj_id = model.body("object").id
    qadr = model.jnt_qposadr[model.joint("object_free").id]
    vadr = model.jnt_dofadr[model.joint("object_free").id]
    table_id = model.geom("table").id
    data.qpos[qadr:qadr + 3] = track["obj"][0, :3, 3]
    data.qpos[qadr + 3:qadr + 7] = Rotation.from_matrix(track["obj"][0, :3, :3]).as_quat()[[3, 0, 1, 2]]
    data.qvel[:] = 0
    data.mocap_pos[:] = hand_p[0]
    data.mocap_quat[:] = hand_q[0]
    mujoco.mj_forward(model, data)
    trajectory = {k: [] for k in ("position", "quaternion", "hand_penetration_mm", "table_penetration_mm",
                                 "hand_normal_force_n", "table_normal_force_n", "speed_m_s", "bottom_mm")}
    contact_force = np.zeros(6)
    failure = None

    def sample(pen, table_pen, hand_force, table_force, speed):
        trajectory["position"].append(data.qpos[qadr:qadr + 3].copy())
        trajectory["quaternion"].append(data.qpos[qadr + 3:qadr + 7].copy())
        trajectory["hand_penetration_mm"].append(pen * 1000)
        trajectory["table_penetration_mm"].append(table_pen * 1000)
        trajectory["hand_normal_force_n"].append(hand_force)
        trajectory["table_normal_force_n"].append(table_force)
        trajectory["speed_m_s"].append(speed)
        rot = Rotation.from_quat(data.qpos[qadr + 3:qadr + 7][[1, 2, 3, 0]]).as_matrix()
        trajectory["bottom_mm"].append(float((geometry.collision_vertices @ rot.T + data.qpos[qadr:qadr + 3])[:, 2].min() * 1000))

    def contacts():
        pen = table_pen = hand_force = table_force = 0.
        for i, contact in enumerate(data.contact):
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if model.geom_bodyid[g1] != obj_id and model.geom_bodyid[g2] != obj_id:
                continue
            other = g2 if model.geom_bodyid[g1] == obj_id else g1
            mujoco.mj_contactForce(model, data, i, contact_force)
            if other == table_id:
                table_pen = max(table_pen, -contact.dist)
                table_force += max(0., contact_force[0])
            else:
                pen = max(pen, -contact.dist)
                hand_force += max(0., contact_force[0])
        return pen, table_pen, hand_force, table_force

    initial = contacts()
    sample(*initial, 0.)
    warning_ids = (int(mujoco.mjtWarning.mjWARN_BADQPOS),
                   int(mujoco.mjtWarning.mjWARN_BADQVEL),
                   int(mujoco.mjtWarning.mjWARN_BADQACC))
    warning_initial = {i: data.warning[i].number for i in warning_ids}
    max_force = 0.0
    for frame in range(1, len(times)):
        peaks = np.zeros(5)
        loads = np.zeros(2)
        for sub in range(10):
            index = (frame - 1) * 10 + sub + 1
            data.mocap_pos[:] = hand_p[index]
            data.mocap_quat[:] = hand_q[index]
            mujoco.mj_step(model, data)
            pen, table_pen, hand_force, table_force = contacts()
            speed = np.linalg.norm(data.qvel[vadr:vadr + 3])
            peaks = np.maximum(peaks, [pen, table_pen, hand_force, table_force, speed])
            loads += [hand_force, table_force]
            max_force = max(max_force, hand_force)
            if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
                failure = "nonfinite"
                break
            if any(data.warning[i].number > warning_initial[i] for i in warning_ids):
                failure = "mujoco_invalid_state_warning"
                break
        sample(peaks[0], peaks[1], loads[0] / 10, loads[1] / 10, peaks[4])
        if failure:
            break
    result = {k: np.asarray(v) for k, v in trajectory.items()}
    n = len(result["position"])
    times = times[:n]
    # Pose labels are interpolated in original time, never smoothed/time-scaled
    # using the training reference, and never written back to the free object.
    ref_p = np.stack([np.interp(times, source_t, track["obj"][:, i, 3]) for i in range(3)], axis=1)
    ref_r = Slerp(source_t, Rotation.from_matrix(track["obj"][:, :3, :3]))(times)
    position_error = np.linalg.norm(result["position"] - ref_p, axis=1)
    rotations = Rotation.from_quat(result["quaternion"][:, [1, 2, 3, 0]])
    angle_error = (rotations.inv() * ref_r).magnitude()
    bottom = result["bottom_mm"]
    bearing = (bottom > 5) & (result["hand_normal_force_n"] > .02 * .15 * 9.81)
    bearing &= result["table_normal_force_n"] < .15 * .15 * 9.81
    lift_start = first_sustained((result["position"][:, 2] - result["position"][0, 2] > .025) & bearing,
                                 max(1, round(.1 / dt)))
    source_lift = first_sustained(track["obj"][:, 2, 3] - track["obj"][0, 2, 3] > .025, 3)
    source_lift_time = source_lift * SOURCE_DT
    transport = times >= source_lift_time
    follow_mask = (position_error < .05) & (angle_error < np.deg2rad(30)) & bearing
    follow = bool(transport.sum() * dt >= .2 and follow_mask[transport].mean() >= .9
                  and follow_mask[-1] and failure is None)
    drop_start = first_sustained(~bearing[lift_start:] if lift_start < n else np.zeros(0, bool), max(1, round(.1 / dt)))
    dropped = bool(lift_start < n and drop_start < n - lift_start)
    no_bearing_transport = bool(transport.any() and first_sustained(~bearing[transport], max(1, round(.1 / dt))) < transport.sum())
    ejected = bool(failure or result["speed_m_s"].max() > 3 or
                   np.linalg.norm(result["position"] - result["position"][0], axis=1).max() > 1)
    pushed = bool(lift_start == n and np.linalg.norm(result["position"][-1, :2] - result["position"][0, :2]) > .025)
    over = np.flatnonzero(position_error > .05)
    metric = dict(position_rmse_mm=float(np.sqrt(np.mean(position_error**2)) * 1000),
                  position_max_error_mm=float(position_error.max() * 1000),
                  rotation_rmse_deg=float(np.degrees(np.sqrt(np.mean(angle_error**2)))),
                  rotation_max_error_deg=float(np.degrees(angle_error.max())),
                  time_to_5cm_s=float(times[over[0]]) if len(over) else None,
                  lifted=lift_start < n, dropped_after_lift=dropped,
                  transport_support_lost=no_bearing_transport, ejected=ejected, pushed=pushed,
                  follow_pass=follow, simulated_frames=n, expected_frames=len(sub_t[::10]),
                  complete=failure is None and n == len(sub_t[::10]), failure=failure,
                  contact_penetration_max_mm=float(result["hand_penetration_mm"].max()),
                  contact_penetration_p95_mm=float(np.percentile(result["hand_penetration_mm"], 95)),
                  contact_normal_force_peak_n=float(max(initial[2], peaks[2]) if n < 2 else max_force),
                  speed_peak_m_s=float(result["speed_m_s"].max()),
                  transport_bearing_fraction=float(bearing[transport].mean()) if transport.any() else None,
                  max_origin_lift_mm=float((result["position"][:, 2] - result["position"][0, 2]).max() * 1000))
    result.update(time_s=times, reference_position=ref_p, reference_quaternion=ref_r.as_quat()[:, [3, 0, 1, 2]],
                  position_error_mm=position_error * 1000, rotation_error_deg=np.degrees(angle_error), bearing=bearing)
    return metric, result


def aggregate(rows):
    numeric = {key for row in rows for key, value in row.items()
               if isinstance(value, (int, float)) and not isinstance(value, bool)}
    result = {}
    for split in ("all", "train", "val", "test"):
        subset = [r for r in rows if split == "all" or r["split"] == split]
        result[split] = dict(sequences=len(subset), metrics={k: summary([r.get(k, np.nan) if r.get(k) is not None else np.nan for r in subset]) for k in sorted(numeric)})
        result[split]["counts"] = {k: sum(bool(r.get(k)) for r in subset) for k in
                                    ("baseline_follow_pass", "baseline_lifted", "baseline_dropped_after_lift",
                                     "baseline_ejected", "baseline_pushed", "friction_1p2_follow_pass", "soft_follow_pass")}
    return result


def number(value, decimals=2):
    return "—" if value is None else f"{value:.{decimals}f}"


def write_summary(report, output):
    records, aggregates = report["sequences"], report["aggregates"]
    rows = [r["metrics"] for r in records]
    all_metrics = aggregates["all"]["metrics"]
    def med(key):
        return all_metrics.get(key, {}).get("median")
    def pair(split, key):
        metric = aggregates[split]["metrics"].get(key, {})
        return f"{number(metric.get('median'))} / {number(metric.get('p90'))}"
    floating = sum(r["object_rest_bottom_mm"] > 5 for r in rows)
    sinking = sum(r["object_rest_bottom_mm"] < -5 for r in rows)
    lines = ["# 原始 DexYCB MANO–物体物理准确性检查", "",
             f"对象：`002_master_chef_can`（object_id=1）；完成 {len(rows)} 条清单序列。原始 MANO，无 Inspire 重定向。", "",
             f"**源标签存在毫米至厘米级几何不一致；在本次 MANO 碰撞代理下，基线自由回放跟随通过 {aggregates['all']['counts']['baseline_follow_pass']}/{len(rows)}。** 动力学结果依赖代理与 mocap 假设，不能把所有失败归因于源标签。", "",
             "## 方法、坐标与分母", "",
             "- 严格限制为 `artifacts/object_reference_002_v3/split_manifest.json`；按 `dexycb.load()` 的最长连续有效手物区间读取，沿用 `_table_frame`、物体原始 pose_y、首个有效物体 XY 的一次性居中。无跨无效帧插值。表面与 MANO 原始标签为 30 Hz；缓存 dt 实测 0.02 s。",
             "- MANO 从 `pose_m[:,0,:48]`、平移 `48:51` 及 meta.mano_calib 对应 betas 读取，通过现有 `mano.decode` 解码；手物应用完全相同的 world_T_camera 与居中。逐序列保存 source_start、被排除帧数及 table_stats。",
             "- 视觉 `textured_simple.obj` 不封闭。主穿透量为：10 个训练凸碰撞块的闭合并集判定顶点 inside，再用该顶点到原始视觉网格的**精确三角形距离**赋负号（混合符号距离，非开口视觉网格的严格 SDF）。另报 `collision_proxy_depth_max_mm`：包含点的凸块内部平面距离最大值，是并集穿透深度的下界，在凸块接缝附近会低估；它不是最小距离。未用稀疏采样估算距离。",
             f"- 每帧保存 778 个顶点的混合 signed distance、凸块深度、穿透计数、最大深度、穿透顶点内 P95，以及含零值的全顶点 P95。阶段 P95 在该阶段全部穿透顶点上汇总；跨序列中位数/P90 给予每条序列相同权重。`dexycb.load()` 有效区间内有 {sum(r['invalid_mano_frames'] for r in rows)} 个 MANO 缺失帧（{sum(r['invalid_mano_frames'] > 0 for r in rows)}/{len(rows)} 序列）；这些帧不进入运动学分母，动力学代理仅用最近有效帧驱动。",
             "- 指尖间隙是每指 distal 主蒙皮权重顶点的最小视觉表面距离；另存解码指尖关节间隙。掌部为 dominant weight=0 的顶点。抓握比例使用完整五指皮肤区域（现有 `_finger_masks`）：拇指和至少另一指的最小无符号间隙均 ≤5 mm。它不证明对向接触、无穿透或承载。",
             "- 接触起点：任一 MANO 顶点表面间隙 ≤15 mm **或已进入碰撞并集**，连续 4 个源样本（首末样本跨度 0.1 s）；抬升：物体原点相对首帧 z >25 mm，连续 4 个源样本。阶段为接近 approach、抓握 grasp、搬运 transport；如抬升早于接触，单独标记，阶段边界仍按时间排序。没有达到阈值则对应阶段为空。",
             "- 静态噪声窗口限于接触/抬升之前，且在相对前段中位静态位姿 ≥8 mm 或 ≥4° 持续 0.1 s 的运动起点前；无静态样本时不填零。线/角加速度来自原始 30 Hz 二阶差分，角增量在固定世界坐标计算。>20 m/s²、>200 rad/s² 为诊断阈值，非真实/错误的硬边界。",
             "- 无手运动：相邻两源帧均无顶点在表面 1 cm 内且无穿透，物体位移 >1 mm 或转角 >1°。分别保存接触前、全部和离桌计数；属于候选跟踪异常，释放后的惯性、滚动及有限采样也能产生这一现象。", "",
             "## 运动学结果：中位数 / P90（mm，比例除外）", "",
             "| split | n | 抓握最大穿透 | 抓握穿透 P95 | 搬运最大穿透 | 搬运拇指+另一指≤5mm比例 | 初始物体底面 | 手穿桌最大值 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for split in ("all", "train", "val", "test"):
        lines.append(f"| {split} | {aggregates[split]['sequences']} | " + " | ".join(pair(split, k) for k in ("grasp_penetration_max_mm", "grasp_penetration_p95_inside_mm", "transport_penetration_max_mm", "transport_grasp_fraction", "object_rest_bottom_mm", "hand_table_penetration_max_mm")) + " |")
    lines += ["", f"初始前 5 个有效源帧底面中位数：>+5 mm 悬空 {floating}/{len(rows)}，<−5 mm 下沉 {sinking}/{len(rows)}。正值代表浮起，负值代表沉入 z=0；未做 z 修正。", "",
              "| 阶段（全部序列） | 有效序列 n | 最大穿透 mm 中位/P90 | 穿透顶点 P95 mm 中位/P90 | 穿透顶点均数 中位/P90 | 掌部间隙中位数 mm 中位/P90 |", "|---|---:|---:|---:|---:|---:|"]
    for phase in PHASES:
        n = all_metrics.get(f"{phase}_penetration_max_mm", {}).get("n", 0)
        lines.append(f"| {phase} | {n} | " + " | ".join(pair("all", f"{phase}_{k}") for k in ("penetration_max_mm", "penetration_p95_inside_mm", "penetrating_vertices_mean", "palm_gap_median_mm")) + " |")
    lines += ["", "| split | 静态平移步进 RMS mm | 静态转动步进 RMS ° | 全程线加速度峰值 m/s² | 角加速度峰值 rad/s² | 无手运动步数 |", "|---|---:|---:|---:|---:|---:|"]
    for split in ("all", "train", "val", "test"):
        lines.append(f"| {split} | " + " | ".join(pair(split, k) for k in ("static_step_translation_rms_mm", "static_step_rotation_rms_deg", "linear_accel_peak_m_s2", "angular_accel_peak_rad_s2", "motion_no_hand_steps")) + " |")
    lines += ["", "## 自由动力学回放", "",
              "- 直接调用 `robot.build_scene_xml` 构造物体/桌面，再移除 Inspire 手。物体质量 0.15 kg（不采用资产 meta.json 的 0.414 kg）；10 个相同凸块、1×1 m 桌面、桌面顶 z=0、重力 −9.81 m/s²。保留训练 `HandObjectEnv` 的桌面 condim=6、扭转/滚动摩擦。0.02 s 控制步、10 个子步（0.002 s），原生 CPU MuJoCo。",
              "- 手为 15 个逐指骨胶囊（MANO 每指顶点按最近骨段分配，70%径向距离拟合半径，夹在3–13 mm）+ 首帧 dominant=0 掌部顶点凸包。掌框架随腕/MCP 运动；指骨随关节连线运动，末节回缩一个半径避免指尖外扩。它近似刚性厚度，不能再现全部皮肤形变/指间软组织；每条拟合尺寸和场景 XML 均保留。",
              "- mocap 在每个物理子步线性插值位置、SLERP 方向；仅初始化写自由物体位姿，速度为零，随后无绑定、无外加物体力、无轨迹覆盖。原始标签时间不使用缓存的平滑/降速轨迹。末尾不足一个0.02 s的时间不模拟，实际时间戳保留。",
              "- 基线物体 geom 摩擦 0.8，手1.0；MuJoCo 默认取接触两侧较大值，因此实际手物滑动摩擦为1.0。摩擦变体显式手物 pair=1.2，桌面不变。soft 变体保持基线有效摩擦1.0，手物 solref=0.05 s、solimp=0.8/0.95/0.005；默认基线 solref=0.02 s。",
              "- 抬起：原点+25 mm、碰撞底面>5 mm、手部法向载荷>重量2%、桌面载荷<重量15%，持续0.1 s。掉落：已经这样抬起后，连续0.1 s失去承载。未抬起的失败另记为 transport_support_lost；不会一律叫掉落。推移：没有抬起且末端XY位移>25 mm。弹出候选：速度>3 m/s、位移>1 m或数值失败；这不单独证明穿透爆炸。",
              "- 跟随通过：源搬运段≥0.2 s，≥90%帧同时承载、位置误差<5 cm、旋转误差<30°，末帧通过且数值完整。旋转误差使用完整SO(3)，圆罐绕轴对称会使该指标偏严格。5 cm首次偏离按回放时间给出，未偏离用空值。",
              "", "| split | n | 基线位置RMSE mm | 最大位置误差 mm | 旋转RMSE ° | 首次>5cm s | 回放最大穿透 mm | 跟随通过 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for split in ("all", "train", "val", "test"):
        lines.append(f"| {split} | {aggregates[split]['sequences']} | " + " | ".join(pair(split, 'baseline_' + k) for k in ("position_rmse_mm", "position_max_error_mm", "rotation_rmse_deg", "time_to_5cm_s", "contact_penetration_max_mm")) + f" | {aggregates[split]['counts']['baseline_follow_pass']} |")
    lines += ["", "| 变体 | 位置RMSE mm 中位/P90 | 最大穿透 mm 中位/P90 | 抬起 | 抬起后掉落 | 推移 | 弹出候选 | 跟随通过 | 完整数值回放 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, _, _ in VARIANTS:
        counts = [sum(bool(r.get(name + '_' + k)) for r in rows) for k in ("lifted", "dropped_after_lift", "pushed", "ejected", "follow_pass", "complete")]
        lines.append(f"| {name} | {pair('all', name+'_position_rmse_mm')} | {pair('all', name+'_contact_penetration_max_mm')} | " + " | ".join(map(str, counts)) + " |")
    lines += ["", "mocap 手不受反作用力：即使源几何只有毫米级不一致，刚性代理被强制穿过自由物体也可能产生很大的弹出力。soft 结果用于检验接触刚度敏感性，不能证明原始标签动力学精确。", "",
              "## 最差序列与解释", "",
              "| 按源抓握/搬运最大穿透排序 | split | 源最大穿透 mm | 初始底面 mm | 基线RMSE mm |", "|---|---|---:|---:|---:|"]
    worst = sorted(rows, key=lambda r: max(r.get('grasp_penetration_max_mm') or 0, r.get('transport_penetration_max_mm') or 0), reverse=True)[:5]
    for r in worst:
        lines.append(f"| `{r['source']}` | {r['split']} | {number(max(r.get('grasp_penetration_max_mm') or 0, r.get('transport_penetration_max_mm') or 0))} | {number(r['object_rest_bottom_mm'])} | {number(r['baseline_position_rmse_mm'])} |")
    lines += ["", "| 按自由回放位置RMSE排序 | split | RMSE mm | 旋转RMSE ° | 弹出候选 |", "|---|---|---:|---:|---|"]
    for r in sorted(rows, key=lambda r: r['baseline_position_rmse_mm'], reverse=True)[:5]:
        lines.append(f"| `{r['source']}` | {r['split']} | {number(r['baseline_position_rmse_mm'])} | {number(r['baseline_rotation_rmse_deg'])} | {r['baseline_ejected']} |")
    lines += ["", f"源抓握最大穿透的跨序列中位数为 {number(med('grasp_penetration_max_mm'))} mm，搬运阶段为 {number(med('transport_penetration_max_mm'))} mm；初始底面中位数为 {number(med('object_rest_bottom_mm'))} mm。这些是对源几何和标定的一致性测量，不受 Inspire PD 跟踪误差影响。",
              "这些标签适合作为带不确定性的运动/接触意图证据；直接把每帧手物相对姿态当作无穿透、可承载的物理抓姿，会引入错误监督。抓握穿透会改变接触时刻和法向力，指尖有间隙时罐体运动也不能证明承载；初始底面偏移会造成自由回放沉降/弹起，桌面标定误差与物体位姿误差尚不能单独分离。无手运动片段需要结合源图像与释放时刻进一步判断，不能把每个标记都定性为跟踪错误。",
              "本次结果只覆盖这26条右手/该物体源标签的所选有效区间。未模拟人体顺应性、肌腱控制或真实皮肤摩擦；不据此断言原始人手动作在真实世界不可实现。", "",
              "## 产物与复现", "",
              "- `sequences.csv`：逐序列平铺指标；`report.json`：全部定义、逐阶段/分割统计、输入校验和、Git版本和运行参数。",
              "- `frames/*_kinematic.csv`：逐源帧指标；`trajectories/*_source.npz`：原始手物轨迹、逐顶点signed distance；`*_baseline.npz` 等：逐控制步自由回放、误差、穿透和载荷。",
              "- `scenes/`：实际生成的场景与掌部凸包；这些资产和报告均不纳入Git。`--render` 额外创建基线RMSE最好/最差及源穿透最差的三张对比PNG（无显示器/GPU）。",
              f"- 运行Git版本 `{report['provenance']['git_revision']}`；脚本SHA256 `{report['provenance']['files'][str(Path(__file__).resolve())]}`。脚本执行时尚未提交的新文件通过校验和精确固定。",
              "", "```bash", "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \\",
              "/data1/jiaozx/DexEffect/.venv/bin/python scripts/check_mano_object_mujoco.py \\",
              "  --split all --out artifacts/mano_mujoco_check_20261113 --render", "```", ""]
    (output / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def render_examples(records, output, geometry):
    """CPU OpenCV wire/surface point projections of source and simulated poses."""
    import cv2
    rows = sorted(records, key=lambda r: r["metrics"]["baseline_position_rmse_mm"])
    worst_pen = max(records, key=lambda r: max(r["metrics"].get("grasp_penetration_max_mm") or 0,
                                              r["metrics"].get("transport_penetration_max_mm") or 0))
    selected = [("best_replay", rows[0]), ("worst_replay", rows[-1]), ("worst_source_penetration", worst_pen)]
    (output / "renders").mkdir(exist_ok=True)
    for label, record in selected:
        stem = record["stem"]
        with np.load(output / "trajectories" / f"{stem}_source.npz") as source:
            v, obj = source["vertices"], source["object"]
            signed = source["visual_signed_distance_m"]
        with np.load(output / "trajectories" / f"{stem}_baseline.npz") as sim:
            time_s, sim_p, sim_q = sim["time_s"], sim["position"], sim["quaternion"]
        indices = np.linspace(0, len(v) - 1, 4).round().astype(int)
        canvas = np.full((620, 1200, 3), 250, np.uint8)
        cv2.putText(canvas, label + '  ' + record['source'].split('/')[-1], (15, 25), 0, .65, (20, 20, 20), 1, cv2.LINE_AA)
        for column, index in enumerate(indices):
            ref_points = geometry.visual.vertices @ obj[index, :3, :3].T + obj[index, :3, 3]
            sim_index = min(int(round(index * SOURCE_DT / (time_s[1] - time_s[0]))), len(sim_p) - 1)
            sim_points = geometry.visual.vertices @ Rotation.from_quat(sim_q[sim_index][[1, 2, 3, 0]]).as_matrix().T + sim_p[sim_index]
            center = obj[index, :3, 3]
            # Fixed scale centered on the recorded object; offscreen ejections
            # remain reported numerically rather than rescaling the hand.
            def project(points, row):
                xy = np.stack([points[:, 0] - center[0], -(points[:, 2] - center[2])], axis=1)
                return (xy * 1300 + [column * 300 + 150, row * 280 + 175]).round().astype(int)
            for row, object_points in enumerate((ref_points, sim_points)):
                bounds = (column * 300, row * 280 + 45, column * 300 + 299, row * 280 + 320)
                for point in project(object_points[::8], row):
                    if bounds[0] <= point[0] <= bounds[2] and bounds[1] <= point[1] <= bounds[3]:
                        cv2.circle(canvas, tuple(point), 1, (70, 140, 30), -1)
                for j, point in enumerate(project(v[index], row)):
                    if bounds[0] <= point[0] <= bounds[2] and bounds[1] <= point[1] <= bounds[3]:
                        cv2.circle(canvas, tuple(point), 1, (40, 40, 210) if signed[index, j] < 0 else (180, 120, 70), -1)
                table_y = int(round(center[2] * 1300 + row * 280 + 175))
                if bounds[1] <= table_y <= bounds[3]:
                    cv2.line(canvas, (bounds[0], table_y), (bounds[2], table_y), (120, 120, 120), 1)
                cv2.putText(canvas, ('source' if row == 0 else 'free replay') + f' t={index * SOURCE_DT:.2f}s', (column * 300 + 8, row * 280 + 65), 0, .45, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(canvas, 'Red: source MANO vertices inside collision union; green: object; X-Z orthographic view', (15, 610), 0, .47, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.imwrite(str(output / "renders" / f"{label}.png"), canvas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("all", "train", "val", "test"), default="all")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/mano_mujoco_check_20261113")
    parser.add_argument("--render", action="store_true", help="write 3 CPU diagnostic PNG comparisons")
    parser.add_argument("--resume", action="store_true", help="reuse completed per-sequence replay results in progress.json")
    args = parser.parse_args()
    paths = Paths()
    manifest_path = ROOT / "artifacts/object_reference_002_v3/split_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["object_id"] == 1
    assert {k: len(v) for k, v in manifest["splits"].items()} == dict(train=20, val=2, test=4)
    selected = [(s, n) for s, names in manifest["splits"].items() for n in names
                if args.split in ("all", s)]
    official = {s: set(sequences(paths.dataset, s, 1)) for s in ("train", "val", "test")}
    for split, name in selected:
        assert name in official[split], (split, name)
    output = args.out.resolve()
    for directory in (output, output / "frames", output / "trajectories", output / "scenes"):
        directory.mkdir(parents=True, exist_ok=True)
    hull_paths = sorted((Path(paths.object_assets) / "1").glob("hull_*.obj"))
    visual_path = Path(paths.dataset) / "models" / YCB[0] / "textured_simple.obj"
    geometry = Geometry(visual_path, hull_paths)
    masks = _finger_masks(paths.mano_model)
    with Path(paths.mano_model).open("rb") as f:
        model_data = _ModelUnpickler(f, encoding="latin1").load()
    dominant = _array(model_data["weights"]).argmax(1)
    source_files = [Path(__file__), manifest_path, visual_path, Path(paths.mano_model), *hull_paths,
                    *[ROOT / "src/handmimic" / f for f in ("data/dexycb.py", "data/mano.py", "data/contact_regions.py", "robot.py", "envs/physics.py", "config.py")]]
    template = build_scene_xml(hull_paths, object_mass=.15, table_height=0,
                               output=output / "scenes/training_template.xml")
    progress_path = output / "progress.json"
    previous = {}
    if args.resume and progress_path.exists():
        previous = {(r["split"], r["source"]): r for r in json.loads(progress_path.read_text())}
    records = []
    started = time.monotonic()
    for i, (split, name) in enumerate(selected):
        print(f"[{i + 1}/{len(selected)}] {split} {name}: source geometry", flush=True)
        track = load_mano_track(paths, name)
        cache_path = manifest_path.parent / split / (name.replace('/', '__') + '.npz')
        with np.load(cache_path) as cache:
            dt = float(cache["dt"])
            assert np.isclose(dt, .02)
        frames, metric, phases, vertex_metrics = kinematics(track, geometry, masks, dominant)
        stem = f"{split}__{name.replace('/', '__')}"
        write_csv(output / "frames" / f"{stem}_kinematic.csv", frames)
        np.savez_compressed(output / "trajectories" / f"{stem}_source.npz",
                            vertices=track["vertices"], joints=track["mano_joints"], object=track["obj"],
                            source_time=track["source_time"], **vertex_metrics)
        directory = output / "scenes" / stem
        directory.mkdir(exist_ok=True)
        metric.update(source=name, split=split)
        dynamic = {}
        old = previous.get((split, name))
        if args.resume and old:
            dynamic = old["dynamic"]
            for label, result in dynamic.items():
                metric.update({f"{label}_{key}": value for key, value in result.items()})
            proxy_report = old["proxy"]
        else:
            proxy = build_hand_proxy(track, masks, dominant, directory)
            for variant in VARIANTS:
                label = variant[0]
                print(f"  {label}: free object replay", flush=True)
                scene = replay_scene(template, proxy, variant, directory / f"{label}.xml")
                result, trajectory = dynamic_replay(track, proxy, scene, geometry, dt)
                np.savez_compressed(output / "trajectories" / f"{stem}_{label}.npz", **trajectory)
                write_csv(output / "frames" / f"{stem}_{label}.csv",
                          {k: v for k, v in trajectory.items() if v.ndim == 1})
                metric.update({f"{label}_{key}": value for key, value in result.items()})
                dynamic[label] = result
            proxy_report = {k: proxy[k] for k in ("capsule_fit", "palm_vertices")}
        source_files += [Path(paths.dataset) / name / f for f in ("pose.npz", "meta.yml")]
        source_files += [Path(track["calibration_path"]), cache_path]
        record = dict(source=name, split=split, stem=stem, metrics=metric, phases=phases,
                      dynamic=dynamic, table_stats=track["table_stats"], world_T_camera=track["world_T_camera"],
                      center=track["center"], proxy=proxy_report)
        records.append(record)
        (output / "progress.json").write_text(json.dumps(clean_json(records), indent=2, ensure_ascii=False))
        print(f"  grasp penetration={metric.get('grasp_penetration_max_mm')} mm; baseline RMSE={dynamic['baseline']['position_rmse_mm']:.1f} mm; elapsed={time.monotonic() - started:.1f}s", flush=True)
    rows = [r["metrics"] for r in records]
    fields = ["source", "split"] + sorted(set().union(*(r.keys() for r in rows)) - {"source", "split"})
    with (output / "sequences.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    source_files.append(manifest_path)
    report = dict(sequences=records, aggregates=aggregate(rows),
                  method=dict(source_hz=30, control_dt=.02, substeps=10, cpu_mujoco=mujoco.__version__,
                              phase_contact_mm=15, phase_lift_mm=25, phase_sustain_source_samples=4,
                              visual_watertight=bool(geometry.visual.is_watertight), mass_kg=.15,
                              variants=VARIANTS, initial_pose="first dexycb.load valid frame; zero velocity",
                              main_signed_distance="exact visual triangle distance; sign from training convex union",
                              collision_proxy="maximum in-piece face clearance for inside vertices; lower bound near internal seams",
                              palm="dominant=0 convex hull at first valid frame",
                              capsule_radius="70th percentile distance of assigned MANO finger skin to nearest segment, 3-13mm"),
                  provenance=dict(git_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                                  git_status=subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).strip(),
                                  command=sys.argv, python=sys.executable, elapsed_s=time.monotonic() - started,
                                  files={str(p.resolve()): sha256(p) for p in dict.fromkeys(source_files)}))
    report = clean_json(report)
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    write_summary(report, output)
    if args.render:
        render_examples(records, output, geometry)
    print(f"Completed {len(records)} sequences: {output}", flush=True)


if __name__ == "__main__":
    main()
