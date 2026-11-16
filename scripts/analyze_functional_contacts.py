#!/usr/bin/env python3
"""Retarget current object references and audit common functional soft contact labels."""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import trimesh
import yaml
from scipy.spatial import cKDTree

from handmimic.data.dexycb import load
from handmimic.data.mano import decode, _ModelUnpickler, _array
from handmimic.data.functional_contact import (
    mano_partition, surface_samples, gaussian, object_contact_field, taxonomy,
    SurfaceDistanceGrid, CONTACT_SCHEMA, surface_taxonomy, surface_sides,
    surface_partition, vertex_normals, facing_weight,
)
from handmimic.data.morphology import Morphology, export_aero, transform


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def gt_track(config, name):
    root = Path(config["dataset"])
    raw = load(root, name)
    meta = yaml.safe_load((root / name / "meta.yml").read_text())
    with np.load(root / name / "pose.npz") as source:
        all_pose = source["pose_m"][:, 0]
        obj0 = source["pose_y"][raw["source_start"], meta["ycb_grasp_ind"]]
    lo, hi = raw["source_start"], raw["source_start"]+len(raw["obj"])
    pose = all_pose[lo:hi]
    valid = np.isfinite(pose).all(-1) & ~np.all(pose == 0, axis=-1) & ~np.all(pose == -1, axis=-1)
    edges = np.diff(np.r_[False, valid, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    if not len(starts):
        raise ValueError(f"no jointly valid MANO interval: {name}")
    k = np.argmax(ends-starts)
    a, b = int(starts[k]), int(ends[k])
    pose = pose[a:b]
    if len(pose) < 10:
        raise ValueError("jointly valid interval shorter than 10 frames")
    beta_path = root / "calibration" / f"mano_{meta['mano_calib'][0]}" / "mano.yml"
    betas = np.asarray(yaml.safe_load(beta_path.read_text())["betas"])
    vertices, joints = decode(config["mano_model"], "right", pose[:, :48], pose[:, 48:], betas)
    world = raw["world_T_camera"]
    center = world[:3, :3] @ obj0[4:] + world[:3, 3]
    center[2] = 0
    vertices = vertices @ world[:3, :3].T + world[:3, 3] - center
    joints = joints @ world[:3, :3].T + world[:3, 3] - center
    error = np.linalg.norm(joints-raw["joints"][a:b], axis=-1)
    if error.mean() > 0.005:
        raise ValueError(f"MANO GT reconstruction mismatch: {error.mean()}")
    with Path(config["mano_model"]).open("rb") as f:
        model = _ModelUnpickler(f, encoding="latin1").load()
    neutral_v, neutral_j = decode(config["mano_model"], "right", np.zeros((1, 48)), np.zeros((1, 3)), betas)
    partition = mano_partition(neutral_v[0], neutral_j[0], _array(model["weights"]))
    faces = np.asarray(model["f"], np.int32)
    mesh = trimesh.Trimesh(neutral_v[0], faces, process=False)
    trimesh.repair.fix_normals(mesh, multibody=True)
    faces = np.asarray(mesh.faces, np.int32)
    points, weights, face_ids, bary = surface_samples(mesh, partition, config["hand_samples"], config["seed"])
    chains = [neutral_j[0, 1+4*f:5+4*f] for f in range(5)]
    side_args = (neutral_j[0, 0], neutral_j[0, [5, 9, 13, 17]], chains)
    sides = surface_sides(neutral_v[0], mesh.vertex_normals, *side_args, partition)
    sample_sides = surface_sides(points, mesh.face_normals[face_ids], *side_args, weights)
    return dict(vertices=vertices.astype(np.float32), joints=joints.astype(np.float32),
                object_pose=raw["obj"][a:b].astype(np.float32), partition=partition,
                faces=faces, sample_partition=weights, sample_faces=face_ids,
                sample_bary=bary.astype(np.float32), neutral_vertices=neutral_v[0],
                side_weights=sides, sample_side_weights=sample_sides,
                surface_partition=surface_partition(partition, sides),
                sample_surface_partition=surface_partition(weights, sample_sides),
                normals=np.asarray(mesh.vertex_normals, np.float32), schema_version=CONTACT_SCHEMA,
                neutral_joints=neutral_j[0], area=float(mesh.area),
                source_frames=np.arange(lo+a, lo+b), reconstruction_error_m=float(error.mean()),
                world_T_camera=world, table_stats=raw["table_stats"], beta_path=str(beta_path))


def fields(config, object_points, object_tree, poses, surface, mano_vertices=None):
    contacts, sample_contacts, fields_out = [], [], []
    for t, pose in enumerate(poses):
        if mano_vertices is None:
            points = transform(surface["sample_points"], pose, surface["sample_links"])
            vertices = transform(surface["vertices"], pose, surface["links"])
            normals = np.einsum("nij,nj->ni", pose[surface["sample_links"], :3, :3], surface["sample_normals"])
            vn = np.einsum("nij,nj->ni", pose[surface["links"], :3, :3], surface["normals"])
        else:
            vertices = mano_vertices[t]
            triangles = vertices[surface["faces"][surface["sample_faces"]]]
            points = np.einsum("ni,nij->nj", surface["sample_bary"], triangles)
            vn = vertex_normals(vertices, surface["faces"])
            normals = np.einsum("ni,nij->nj", surface["sample_bary"], vn[surface["faces"][surface["sample_faces"]]])
            normals /= np.linalg.norm(normals, axis=-1, keepdims=True).clip(1e-12)
        # Object is rigid: evaluate all labels in a common object-local coordinate.
        object_pose = poses[t] if mano_vertices is not None else surface["object_pose"][t]
        rotation, position = object_pose[:3, :3], object_pose[:3, 3]
        local_points = (points-position) @ rotation
        local_vertices = (vertices-position) @ rotation
        distance, nearest = object_tree.query(local_points)
        sample_contacts.append(gaussian(distance, config["sigma_m"])*facing_weight(local_points, normals @ rotation, nearest, .001))
        distance, nearest = object_tree.query(local_vertices)
        contacts.append(gaussian(distance, config["sigma_m"])*facing_weight(local_vertices, vn @ rotation, nearest, .001))
        fields_out.append(object_contact_field(object_points, local_points,
                                               surface["sample_surface_partition"], config["sigma_m"],
                                               hand_normals=normals @ rotation))
    full_field = np.asarray(fields_out, np.float16)
    return dict(vertex_contact=np.asarray(contacts, np.float16),
                vertex_grasp_contact=np.asarray(contacts, np.float16)*surface["side_weights"][:, 0],
                sample_contact=np.asarray(sample_contacts, np.float16),
                object_surface_field=full_field,
                object_field=full_field.reshape(len(poses), len(object_points), 18, 3)[..., 0])


def metrics(target, actual, support, object_area, hand_area, sample_contacts):
    target, actual = target.astype(np.float32), actual.astype(np.float32)
    intersection = np.minimum(target, actual).sum((0, 1), dtype=np.float64)
    union = np.maximum(target, actual).sum((0, 1), dtype=np.float64)
    gt_mass = target.sum((0, 1), dtype=np.float64)
    actual_mass = actual.sum((0, 1), dtype=np.float64)
    active = gt_mass > max(1e-6, target.shape[0]*target.shape[1]*0.0001)
    # Soft co-activation, including cross-region mistakes; no argmax training labels.
    confusion = target.reshape(-1, 18).T @ actual.reshape(-1, 18)
    return dict(intersection=intersection.tolist(), union=union.tolist(),
                gt_mass=gt_mass.tolist(), actual_mass=actual_mass.tolist(),
                region_soft_iou=np.divide(intersection, union, out=np.zeros(18), where=union>0).tolist(),
                supported_micro_iou=float(intersection[support].sum()/max(union[support].sum(), 1e-12)),
                all_region_micro_iou=float(intersection.sum()/max(union.sum(), 1e-12)),
                active_gt_regions=(np.flatnonzero(active)+1).tolist(),
                unsupported_gt_mass_fraction=float(gt_mass[~support].sum()/max(gt_mass.sum(), 1e-12)),
                mean_gt_object_soft_area_cm2=float(target.max(-1).mean()*object_area*1e4),
                mean_actual_object_soft_area_cm2=float(actual.max(-1).mean()*object_area*1e4),
                mean_hand_soft_area_cm2=float(sample_contacts.astype(np.float32).mean()*hand_area*1e4),
                region_coactivation=confusion.tolist())


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", default="configs/functional_contact_002.yaml")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--sources", nargs="*", help="Optional explicit subset; default full existing manifest")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    if config.get("schema_version") != CONTACT_SCHEMA:
        raise ValueError("surface-side labels require functional_surface_v2 config")
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    if args.render_only:
        from handmimic.functional_visualize import render_experiment
        render_experiment(config)
        return
    started = time.monotonic()
    aero_urdf, aero_check = export_aero(config["aero_mjcf"], output / "aero_kinematic")
    hands = {name: Morphology(name, spec, config, aero_urdf) for name, spec in config["hands"].items()}
    assets = output / "surfaces"
    assets.mkdir(exist_ok=True)
    for name, hand in hands.items():
        np.savez_compressed(assets / f"{name}.npz", **hand.surface,
                            neutral_poses=hand.neutral, joint_names=hand.joint_names,
                            link_names=hand.link_names, support_mask=hand.support)
    object_path = Path(config["dataset"]) / "models/002_master_chef_can/textured_simple.obj"
    obj = trimesh.load(object_path, force="mesh", process=False)
    object_points, _ = trimesh.sample.sample_surface(obj, config["object_samples"], seed=config["seed"])
    dense, _ = trimesh.sample.sample_surface(obj, config["object_distance_samples"], seed=config["seed"]+1)
    distance_points = np.concatenate((dense, obj.vertices))
    sample_tree = cKDTree(distance_points)
    tree = SurfaceDistanceGrid(distance_points, 3*config["sigma_m"], config["distance_grid_m"])
    # Independent on-surface sample probes quantify the distance discretization.
    probes, _ = trimesh.sample.sample_surface(obj, 10000, seed=config["seed"]+2)
    distance_error = sample_tree.query(probes)[0]
    rng = np.random.default_rng(config["seed"]+3)
    grid_probes = probes + rng.normal(0, .012, probes.shape)
    reference_distance = sample_tree.query(grid_probes)[0]
    evaluated = tree.query(grid_probes)[0]
    relevant = reference_distance < 3*config["sigma_m"]
    grid_error = np.abs(evaluated[relevant]-reference_distance[relevant])
    from handmimic.data.functional_contact import simplify_surface
    display = simplify_surface(obj, config["render_voxel_m"])
    object_vertex_sample = cKDTree(object_points).query(display.vertices)[1]
    np.savez_compressed(assets / "object.npz", points=object_points.astype(np.float32),
                        vertices=display.vertices.astype(np.float32), faces=display.faces,
                        vertex_sample=object_vertex_sample, area=obj.area)
    manifest = json.loads(Path(config["manifest"]).read_text())
    sources = [(split, name) for split, names in manifest["splits"].items() for name in names
               if args.sources is None or name in args.sources]
    report = dict(config=config, source_git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  schema_version=CONTACT_SCHEMA, taxonomy=taxonomy(), surface_taxonomy=surface_taxonomy(),
                  aero_fk_check=aero_check,
                  object_sampling_error_mm=dict(mean=float(distance_error.mean()*1000),
                                                p95=float(np.quantile(distance_error, .95)*1000),
                                                max=float(distance_error.max()*1000)),
                  distance_grid_error_mm=dict(mean=float(grid_error.mean()*1000),
                                             p95=float(np.quantile(grid_error, .95)*1000),
                                             max=float(grid_error.max()*1000)),
                  clips=[], semantics="54 anatomical surface channels; object_field is palmar-only, normal-facing geometric proximity; not force or feasibility")
    paths = [Path(args.config), Path(config["manifest"]), Path(config["mano_model"]), object_path]
    paths += list(Path("src/handmimic/data").glob("*.py")) + [Path(__file__)]
    paths += [Path(p) for hand in hands.values() for p in hand.assets]
    paths += list(Path(config["aero_mjcf"]).parent.rglob("*.xml"))
    paths += list(Path(config["aero_mjcf"]).parent.rglob("*.STL"))
    for number, (split, name) in enumerate(sources):
        directory = output / "sequences" / name.split("/")[-1]
        directory.mkdir(parents=True, exist_ok=True)
        gt = gt_track(config, name)
        paths.extend([Path(config["dataset"]) / name / "pose.npz", Path(gt["beta_path"])])
        surface = {key: gt[key] for key in ("faces", "sample_faces", "sample_bary", "sample_partition",
                                          "sample_surface_partition", "side_weights")}
        mano = fields(config, object_points, tree, gt["object_pose"], surface, gt["vertices"])
        np.savez_compressed(directory / "mano.npz", **{k: v for k, v in gt.items()
                            if k not in ("table_stats", "beta_path")}, **mano)
        if number == 0:
            np.savez_compressed(assets / "mano.npz", vertices=gt["neutral_vertices"],
                                faces=gt["faces"], partition=gt["partition"], joints=gt["neutral_joints"],
                                side_weights=gt["side_weights"], surface_partition=gt["surface_partition"],
                                normals=gt["normals"], schema_version=CONTACT_SCHEMA)
        strength = mano["object_field"].astype(np.float32).max(-1).mean(-1)
        contacting = np.flatnonzero(strength > .02)
        clip = dict(source=name, split=split, frames=len(gt["vertices"]), fps=30,
                    source_start=int(gt["source_frames"][0]), source_end=int(gt["source_frames"][-1]),
                    reconstruction_error_m=gt["reconstruction_error_m"], table_stats=gt["table_stats"],
                    peak_contact_frame=int(strength.argmax()),
                    last_contact_frame=int(contacting[-1]) if len(contacting) else None, hands={})
        print(f"[{number+1}/{len(sources)}] {name}: {clip['frames']} valid frames", flush=True)
        for hand_name, hand in hands.items():
            stage_start = time.monotonic()
            retarget = hand.retarget(gt["joints"])
            retarget_seconds = time.monotonic()-stage_start
            sample_surface = dict(hand.surface, object_pose=gt["object_pose"])
            actual = fields(config, object_points, tree, retarget["poses"], sample_surface)
            np.savez_compressed(directory / f"{hand_name}.npz", **retarget, **actual, schema_version=CONTACT_SCHEMA,
                                source_frames=gt["source_frames"], support_mask=hand.support)
            m = metrics(mano["object_field"], actual["object_field"], hand.support,
                        obj.area, hand.surface["area"], actual["sample_contact"])
            m.update(tip_error_mm=float(retarget["tip_error_m"].mean()*1000),
                     side_contact_mass=actual["object_surface_field"].astype(np.float32).reshape(-1, 18, 3).sum((0, 1), dtype=np.float64).tolist(),
                     target_error_mm=float(retarget["target_error_m"].mean()*1000),
                     max_limit_violation=retarget["max_limit_violation"],
                     max_mimic_error=retarget["max_mimic_error"],
                     max_bound_projection=retarget["max_bound_projection"],
                     retarget_seconds=retarget_seconds,
                     supported_regions=(np.flatnonzero(hand.support)+1).tolist())
            clip["hands"][hand_name] = m
            print(f"  {hand_name}: tip {m['tip_error_mm']:.1f} mm, supported IoU {m['supported_micro_iou']:.3f}, "
                  f"limit {m['max_limit_violation']:.4g}, {time.monotonic()-stage_start:.1f}s "
                  f"(retarget {retarget_seconds:.1f}s)", flush=True)
        report["clips"].append(clip)
        (output / "report.partial.json").write_text(json.dumps(report, indent=2))
    report["aggregate"] = {}
    for hand_name, hand in hands.items():
        result = {}
        for split in manifest["splits"]:
            selected = [c for c in report["clips"] if c["split"] == split]
            if not selected:
                continue
            ms = [c["hands"][hand_name] for c in selected]
            intersection = np.asarray([m["intersection"] for m in ms]).sum(0)
            union = np.asarray([m["union"] for m in ms]).sum(0)
            mass = np.asarray([m["gt_mass"] for m in ms]).sum(0)
            result[split] = dict(clips=len(selected), frames=sum(c["frames"] for c in selected),
                                 tip_error_mm=float(np.average([m["tip_error_mm"] for m in ms],
                                                              weights=[c["frames"] for c in selected])),
                                 supported_micro_iou=float(intersection[hand.support].sum()/max(union[hand.support].sum(), 1e-12)),
                                 region_soft_iou=(intersection/union.clip(1e-12)).tolist(),
                                 unsupported_gt_mass_fraction=float(mass[~hand.support].sum()/max(mass.sum(), 1e-12)),
                                 max_limit_violation=max(m["max_limit_violation"] for m in ms),
                                 max_mimic_error=max(m["max_mimic_error"] for m in ms))
        report["aggregate"][hand_name] = result
    report["source_sha256"] = {str(p): digest(p) for p in sorted(set(paths))}
    report["elapsed_seconds"] = time.monotonic()-started
    (output / "report.json").write_text(json.dumps(report, indent=2))
    (output / "report.partial.json").unlink(missing_ok=True)
    from handmimic.functional_visualize import render_experiment
    render_experiment(config)


if __name__ == "__main__":
    main()
