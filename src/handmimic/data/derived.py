"""Versioned pre-grasp derivation. Raw HOI is retained, never a dynamics label."""

from pathlib import Path
import numpy as np
import torch
import trimesh
from ..models import state as st
from ..robot import InspireKinematics, JOINT_NAMES
from ..rotations import apply, exp, log, mul, conj, normalize
from ..schema import CACHE_VERSION


def geometry_assets(mesh, root, seed=0):
    """Surface normals + auditable SDF/proxy cached once per object, outside runs."""
    root = Path(root)
    points, faces = trimesh.sample.sample_surface(mesh, 64, seed=seed)
    # Exact body-axis extrema make support geometry auditable; sampled normals
    # alone can miss the bottom of a small object by several millimeters.
    for i, (axis, sign) in enumerate(((a, b) for a in range(3) for b in (-1, 1))):
        vertex = int(np.argmax(np.asarray(mesh.vertices)[:, axis] * sign))
        points[i] = mesh.vertices[vertex]
        faces[i] = mesh.vertex_faces[vertex][mesh.vertex_faces[vertex] >= 0][0]
    np.save(root / "points.npy", points.astype(np.float32))
    np.save(root / "normals.npy", mesh.face_normals[faces].astype(np.float32))
    np.savez_compressed(root / "surface_mesh.npz",
                        vertices=np.asarray(mesh.vertices, np.float32),
                        faces=np.asarray(mesh.faces, np.int32))
    sdf_path = root / "geometry_v2.npz"
    if not sdf_path.exists():
        import xml.etree.ElementTree as ET
        from scipy.spatial import ConvexHull

        lo, hi = mesh.bounds[0] - 0.025, mesh.bounds[1] + 0.025
        axes = [np.linspace(lo[i], hi[i], 24) for i in range(3)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
        query = grid.reshape(-1, 3)
        signed = np.full(len(query), np.inf)
        sources = []
        scene = root / "scene.xml"
        if scene.exists():
            for el in ET.parse(scene).getroot().findall("asset/mesh"):
                if el.attrib.get("name", "").startswith("object_mesh_"):
                    sources.append(el.attrib["file"])
        if not sources:
            raise ValueError("build collision scene before geometry cache")
        for source in sources:
            piece = trimesh.load(source, force="mesh", process=False).convex_hull
            equations = ConvexHull(piece.vertices).equations
            inside = (query @ equations[:, :3].T + equations[:, 3]).max(-1) <= 0
            # Convex collision pieces have few faces, avoiding the enormous raw
            # textured mesh proximity query and any new spatial-index dependency.
            distances = []
            for chunk in np.array_split(query, 54):
                _, dist, _ = trimesh.proximity.closest_point_naive(piece, chunk)
                distances.append(dist)
            dist = np.concatenate(distances)
            signed = np.minimum(signed, np.where(inside, -dist, dist))
        np.savez_compressed(
            sdf_path,
            version=CACHE_VERSION,
            points=points,
            normals=mesh.face_normals[faces],
            sdf=signed.reshape(24, 24, 24),
            sdf_sign_valid=True,
            bounds=np.array([lo, hi]),
            collision_proxy="scene.xml convex decomposition",
            collision_sources=np.array(sources),
            sdf_method="minimum signed Euclidean distance of exact convex collision pieces",
        )


def surface_patches(root, anchors, radii):
    """Connected full-mesh neighborhoods; never average sparse points across sides."""
    from scipy.spatial import cKDTree

    root = Path(root)
    with np.load(root / "surface_mesh.npz") as d:
        mesh = trimesh.Trimesh(d["vertices"], d["faces"], process=False)
    centers, normals = np.asarray(mesh.triangles_center), np.asarray(mesh.face_normals)
    tree = cKDTree(centers)
    nearest = tree.query(anchors.reshape(-1, 3))[1]
    adjacency = [[] for _ in centers]
    for a, b in mesh.face_adjacency:
        adjacency[a].append(b)
        adjacency[b].append(a)
    patches, outward = [], []
    for anchor, radius, first in zip(anchors.reshape(-1, 3), radii.reshape(-1), nearest):
        seen, pending = {int(first)}, [int(first)]
        while pending:
            face = pending.pop()
            for neighbor in adjacency[face]:
                if neighbor not in seen and np.linalg.norm(centers[neighbor] - anchor) <= radius:
                    if np.dot(normals[neighbor], normals[first]) > 0.3:
                        seen.add(neighbor)
                        pending.append(neighbor)
        local = centers[sorted(seen)]
        # Include the actual HOI medoid, with seven samples on its connected patch.
        chosen = local[np.linspace(0, len(local) - 1, 7).astype(int)]
        patches.append(np.concatenate((anchor[None], chosen), 0))
        outward.append(normals[first])
    patch = np.asarray(patches, np.float32).reshape(*anchors.shape[:-1], 8, 3)
    outward = np.asarray(outward, np.float32).reshape(anchors.shape)
    sparse = np.load(root / "points.npy")
    sparse_normal = np.load(root / "normals.npy")
    d2 = ((sparse[None, None] - anchors[:, :, None]) ** 2).sum(-1)
    same_side = (sparse_normal[None, None] * outward[:, :, None]).sum(-1) > 0.3
    mask = np.exp(-d2 / np.maximum(radii[:, :, None], 0.008) ** 2) * same_side
    return dict(intent_patch=patch, intent_normal=outward,
                intent_patch_mask=mask.astype(np.float32))


def derive_reference(raw, scene, dt):
    from ..envs.physics import HandObjectEnv

    s = torch.tensor(raw["states"], dtype=torch.float32)
    fk = InspireKinematics()
    env = HandObjectEnv(scene, dt=dt)
    try:
        clearance = np.asarray([env.reset_clearance(x, hand_only=True) for x in s], np.float32)
        contact = np.asarray(raw["contacts"]).copy()
        persistent = np.stack(
            [np.convolve(contact[:, i], np.ones(5) / 5, mode="same") for i in range(5)], -1
        ).astype(np.float32)
        paired_touch = (persistent[:, 0] > 0.20) & (persistent[:, 1:5].max(-1) > 0.20)
        touch = np.flatnonzero(paired_touch)
        if not len(touch):
            touch = np.flatnonzero(persistent.max(-1) > 0.35)
        grasp_frame = int(touch[0]) if len(touch) else min(25, len(s) - 1)
        grasp_frame = max(1, grasp_frame)
        resting = s[0].clone()
        resting[st.OP][2] -= env.clearance(resting[None])[0] - 0.001
        open_q = torch.stack([fk.expand(torch.zeros(6))[j] for j in JOINT_NAMES])
        corrected = []
        swept = []
        last = None
        for t in range(grasp_frame + 1):
            x = s[t].clone()
            x[st.OP], x[st.OQ] = resting[st.OP], resting[st.OQ]
            x[st.Q] = open_q
            # Move opposite the approach direction; table collisions also need a
            # vertical component. Validate each target and swept intermediates.
            away = x[st.WP] - resting[st.OP]
            away[2] = away[2].abs() + 0.04
            away = away / away.norm().clamp_min(0.001)
            for _ in range(100):
                if env.reset_clearance(x, hand_only=True) >= 0.001:
                    break
                x[st.WP] += 0.003 * away
            else:
                raise ValueError("no collision-free open pre-grasp found")
            if last is not None:
                delta = x[st.WP] - last[st.WP]
                x[st.WP] = last[st.WP] + delta * min(1.0, 0.003 / max(float(delta.norm()), 1e-8))
                dr = log(mul(conj(last[st.WQ]), x[st.WQ]))
                x[st.WQ] = normalize(
                    mul(last[st.WQ], exp(dr * min(1.0, 0.03 / max(float(dr.norm()), 1e-8))))
                )
                checks = []
                for alpha in (0.25, 0.5, 0.75, 1.0):
                    y = last.clone()
                    y[st.WP] = last[st.WP] + alpha * (x[st.WP] - last[st.WP])
                    y[st.WQ] = normalize(
                        mul(last[st.WQ], exp(alpha * log(mul(conj(last[st.WQ]), x[st.WQ]))))
                    )
                    checks.append(env.reset_clearance(y, hand_only=True))
                if min(checks) < -0.0005:
                    x = last.clone()
                    checks = [env.reset_clearance(x, hand_only=True)]
                swept.append(min(checks))
            else:
                swept.append(env.reset_clearance(x, hand_only=True))
            x[st.TP], x[st.TQ], x[st.TJ] = x[st.WP], x[st.WQ], open_q[st.DRIVES]
            corrected.append(x)
            last = x
        # Extend reference TIME rather than freezing a speed-limited wrist far
        # from the object. The object effect remains the original immutable path.
        calibration = fk.enclosure_calibration()
        goal = s[grasp_frame].clone()
        goal[st.OP], goal[st.OQ] = resting[st.OP], resting[st.OQ]
        goal[st.Q] = open_q
        pp, pq = fk.palm_pose(goal[None, st.WP], goal[None, st.WQ], goal[None, st.Q])
        center = pp + apply(pq, torch.tensor(calibration["center"])[None])
        goal[st.WP] += resting[st.OP] - center[0]
        for _ in range(120):
            if env.reset_clearance(goal, hand_only=True) >= 0.0005:
                break
            goal[st.WP][2] += 0.002
        else:
            raise ValueError("no feasible near-object palm region")
        # Collision checked overhead route, all static hand states remain empty.
        overhead = max(float(last[st.WP][2]), float(goal[st.WP][2])) + 0.30
        waypoints = []
        retreat = last.clone()
        horizontal = last[st.WP] - resting[st.OP]
        horizontal[2] = 0
        horizontal = horizontal / horizontal.norm().clamp_min(0.001)
        retreat[st.WP] += horizontal * 0.08
        waypoints.append(retreat)
        high = retreat.clone()
        high[st.WP][2] = overhead
        waypoints.append(high)
        high = goal.clone()
        high[st.WP][2] = overhead
        waypoints.append(high)
        waypoints.append(goal)
        for waypoint in waypoints:
            for _ in range(600):
                dp = waypoint[st.WP] - last[st.WP]
                dr = log(mul(conj(last[st.WQ]), waypoint[st.WQ]))
                if dp.norm() < 1e-5 and dr.norm() < 1e-5:
                    break
                ratio = min(
                    1.0, 0.003 / max(float(dp.norm()), 1e-8), 0.03 / max(float(dr.norm()), 1e-8)
                )
                x = last.clone()
                x[st.WP] += dp * ratio
                x[st.WQ] = normalize(mul(last[st.WQ], exp(dr * ratio)))
                checks = []
                for alpha in (0.25, 0.5, 0.75, 1.0):
                    y = last.clone()
                    y[st.WP] = last[st.WP] + alpha * (x[st.WP] - last[st.WP])
                    y[st.WQ] = normalize(
                        mul(last[st.WQ], exp(alpha * log(mul(conj(last[st.WQ]), x[st.WQ]))))
                    )
                    checks.append(env.reset_clearance(y, hand_only=True))
                if min(checks) < -0.0005:
                    raise ValueError(
                        f"pregrasp route blocked near {last[st.WP].tolist()} toward {waypoint[st.WP].tolist()}; clearance={min(checks)}"
                    )
                x[st.TP], x[st.TQ], x[st.TJ] = x[st.WP], x[st.WQ], open_q[st.DRIVES]
                corrected.append(x)
                swept.append(min(checks))
                last = x
            else:
                raise ValueError("pregrasp route exceeds finite construction budget")
        approach = torch.stack(corrected)
        raw_frames = torch.arange(len(approach)).clamp_max(len(s) - 1)
        # Confidence belongs to hints and policy goals, never to the WM inputs.
        jumps = np.r_[0.0, np.linalg.norm(np.diff(s[:, st.WP].numpy(), axis=0), axis=-1)]
        confidence = np.exp(
            -np.square(np.maximum(0.0, -clearance) / 0.003) - np.square(jumps / 0.03)
        )
        hint_confidence = persistent * confidence[:, None]
        anchors = np.asarray(raw["anchors"])
        # Outward hint normals from object-frame surface neighborhood, not forces.
        root = Path(scene).parent
        pts = np.load(root / "points.npy")
        normals = np.load(root / "normals.npy")
        nearest = ((anchors[:, :, None, :] - pts[None, None, :, :]) ** 2).sum(-1).argmin(-1)
        # Human contacts specify surface regions and timing, never robot forces.
        # A per-finger local medoid avoids averaging anchors across opposite sides.
        intent_anchor = anchors.copy()
        intent_radius = np.full(contact.shape, 0.012, np.float32)
        stability = np.ones_like(contact, np.float32)
        for finger in range(5):
            for frame in range(len(anchors)):
                lo, hi = max(0, frame - 2), min(len(anchors), frame + 3)
                active = persistent[lo:hi, finger] > 0.15
                candidates = anchors[lo:hi, finger][active]
                if len(candidates) < 2:
                    continue
                # Reject temporal jumps into another contact patch before smoothing.
                candidates = candidates[np.linalg.norm(candidates - anchors[frame, finger], axis=-1) < 0.025]
                if len(candidates) < 2:
                    continue
                medoid = candidates[np.argmin(np.linalg.norm(candidates[:, None] - candidates[None], axis=-1).sum(-1))]
                intent_anchor[frame, finger] = medoid
                spread = np.linalg.norm(candidates - medoid, axis=-1)
                intent_radius[frame, finger] = np.clip(0.008 + np.quantile(spread, 0.75), 0.008, 0.025)
                stability[frame, finger] = np.exp(-np.square(spread.max() / 0.03))
        intent_nearest = ((intent_anchor[:, :, None, :] - pts[None, None, :, :]) ** 2).sum(-1).argmin(-1)
        intent_confidence = (persistent * stability).astype(np.float32)
        intent_opposition = np.minimum(intent_confidence[:, 0], intent_confidence[:, 1:5].max(-1))
        lifted = s[:, st.OP][:, 2].numpy() - float(s[0, st.OP][2]) > 0.025
        touching = intent_confidence.max(-1) > 0.25
        paired = intent_opposition > 0.25
        intent_phase = np.stack((~touching & ~lifted, touching & ~paired & ~lifted,
                                 paired & ~lifted, lifted), -1).astype(np.float32)
        patches = surface_patches(root, intent_anchor, intent_radius)
        approach_direction = approach[1:, st.WP] - approach[:-1, st.WP]
        approach_direction = torch.cat((approach_direction, approach_direction[-1:])).numpy()
        pp, pq = fk.palm_pose(approach[:, st.WP], approach[:, st.WQ], approach[:, st.Q])
        palm_relative = apply(conj(approach[:, st.OQ]), pp - approach[:, st.OP])
        calibration = fk.enclosure_calibration()
        values = dict(raw)
        values.update(
            version=CACHE_VERSION,
            states=s.numpy(),
            raw_states=s.numpy(),
            clearance=clearance,
            approach_states=approach.numpy(),
            approach_confidence=np.exp(-np.square(np.minimum(0.0, np.array(swept)) / 0.003)).astype(
                np.float32
            ),
            raw_reference_confidence=confidence.astype(np.float32),
            derived_revision=3,
            approach_direction=approach_direction,
            palm_relative=palm_relative.numpy(),
            palm_quaternion=pq.numpy(),
            hint_normals=normals[nearest],
            hint_confidence=hint_confidence.astype(np.float32),
            intent_anchor=intent_anchor.astype(np.float32),
            intent_normal=normals[intent_nearest].astype(np.float32),
            intent_radius=intent_radius,
            intent_confidence=intent_confidence,
            intent_phase=intent_phase,
            intent_opposition=intent_opposition.astype(np.float32),
            robot_reachability=confidence.astype(np.float32),
            swept_clearance=np.asarray(swept, np.float32),
            approach_correction=(approach[:, st.WP] - s[raw_frames, st.WP]).numpy(),
            valid_approach_end=len(approach) - 1,
            grasp_frame=grasp_frame,
            effect_end=len(s) - 1,
            effect_spatial_modified=False,
            palm_calibration_tips=calibration["tips"],
            palm_region_center=calibration["center"],
            palm_region_half_extent=calibration["half_extent"],
        )
        values.update(patches)
        return values
    finally:
        env.close()


def upgrade_cache(cfg, split=None):
    """Explicit migration of v1 references; no retargeting or source-data mutation."""
    from .dexycb import YCB

    root = Path(cfg.paths.cache)
    reports = []
    for p in sorted(root.glob(f"{split or '*'}/*.npz")):
        with np.load(p) as data:
            if "version" not in data or (
                int(data["version"]) == CACHE_VERSION and int(data.get("derived_revision", 0)) == 3
            ):
                continue
            raw = {k: data[k] for k in data.files}
        oid = int(raw["object_id"])
        obj = root / "objects" / str(oid)
        mesh = trimesh.load(
            Path(cfg.paths.dataset) / "models" / YCB[oid - 1] / "textured_simple.obj",
            force="mesh",
            process=False,
        )
        geometry_assets(mesh, obj, cfg.seed)
        derived = derive_reference(raw, obj / "scene.xml", float(raw["dt"]))
        # Keep old references in a separate versioned directory for baseline use.
        backup = root / "baseline_v1" / p.parent.name / p.name
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            import shutil

            shutil.copy2(p, backup)
        temp = p.with_suffix(".v2.tmp.npz")
        np.savez_compressed(temp, **derived)
        temp.replace(p)
        reports.append(
            dict(
                path=str(p),
                grasp_frame=int(derived["grasp_frame"]),
                max_correction_m=float(
                    np.linalg.norm(derived["approach_correction"], axis=-1).max()
                ),
            )
        )
    return reports
