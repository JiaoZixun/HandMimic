"""Create auditable, versioned reference clips and collision scenes without dynamics labels."""

from pathlib import Path
import json
import numpy as np
import torch
import trimesh
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp
from .dexycb import load, sequences, YCB
from .retarget import Retargeter
from .geometry import closest_surface, surface_descriptor
from ..robot import build_scene_xml
from ..models import state as st
from ..schema import CACHE_VERSION
from .derived import derive_reference, geometry_assets


def interpolate_pose(p, q, src, dst):
    pos = interp1d(src, p, axis=0)(dst)
    quat = Slerp(src, Rotation.from_quat(q[:, [1, 2, 3, 0]]))(dst).as_quat()[:, [3, 0, 1, 2]]
    return pos, quat


def prepare(cfg, names=None, limit=1, object_id=None, split="train"):
    root = Path(cfg.paths.dataset)
    cache = Path(cfg.paths.cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    names = names or list(sequences(root, split, object_id))[:limit]
    if not names:
        raise ValueError("no matching right-hand sequences")
    r = Retargeter()
    reports = []
    for name in names:
        try:
            out = cache / split / (name.replace("/", "__") + ".npz")
            if out.exists():
                with np.load(out) as cached:
                    if (
                        int(cached["version"]) == CACHE_VERSION
                        and int(cached.get("derived_revision", 0)) == 2
                        and abs(float(cached["dt"]) - cfg.dt) < 1e-8
                    ):
                        reports.append(dict(name=name, path=str(out), reused=True))
                        print(json.dumps(reports[-1]), flush=True)
                        continue
            d = load(root, name)
            oid = d["object_id"]
            objdir = cache / "objects" / str(oid)
            objdir.mkdir(parents=True, exist_ok=True)
            mesh = trimesh.load(
                root / "models" / YCB[oid - 1] / "textured_simple.obj", force="mesh", process=False
            )
            points = surface_descriptor(mesh, 64, seed=cfg.seed)
            np.save(objdir / "points.npy", points.astype(np.float32))
            hull_root = Path(cfg.paths.object_assets) / str(oid)
            hulls = sorted(hull_root.glob("hull_*.obj"))
            if not hulls:
                # Concave YCB assets must be decomposed, not silently convexified.
                import coacd

                pieces = coacd.run_coacd(
                    coacd.Mesh(mesh.vertices, mesh.faces),
                    threshold=0.05,
                    max_convex_hull=32,
                    preprocess_mode="auto",
                    seed=cfg.seed,
                )
                hulls = []
                for k, (v, f) in enumerate(pieces):
                    path = objdir / f"hull_{k}.obj"
                    trimesh.Trimesh(v, f).export(path)
                    hulls.append(path)
            build_scene_xml(hulls, output=objdir / "scene.xml")
            geometry_assets(mesh, objdir, cfg.seed)
            hand = r(d["joints"])
            src = np.arange(len(hand)) / 30.0
            dst = np.arange(0, src[-1] + 1e-8, cfg.dt)
            s = st.initial_state(len(dst)).numpy()
            s[:, st.WP], s[:, st.WQ] = interpolate_pose(hand[:, :3], hand[:, 3:7], src, dst)
            s[:, st.Q] = interp1d(src, hand[:, 7:19], axis=0)(dst)
            oq = Rotation.from_matrix(d["obj"][:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]
            s[:, st.OP], s[:, st.OQ] = interpolate_pose(d["obj"][:, :3, 3], oq, src, dst)
            s[:, st.TP], s[:, st.TQ] = s[:, st.WP], s[:, st.WQ]
            s[:, st.TJ] = s[:, st.Q][:, st.DRIVES.numpy()]
            # Human contacts are soft geometry labels, never ground-truth force labels.
            jt = interp1d(src, d["joints"][:, [4, 8, 12, 16, 20]], axis=0)(dst)
            R = Rotation.from_quat(s[:, st.OQ][:, [1, 2, 3, 0]]).as_matrix()
            local = np.einsum("tji,tkj->tki", R, jt - s[:, None, st.OP])
            nearest, dist = closest_surface(mesh, local.reshape(-1, 3))
            anchors = nearest.reshape(-1, 5, 3).astype(np.float32)
            contact = np.exp(-np.square(dist.reshape(-1, 5) / 0.015)).astype(np.float32)
            lifted = s[:, st.OP][:, 2] - s[0, st.OP][2] > 0.025
            touched = contact.max(-1) > 0.4
            grasp = (contact[:, 0] > 0.3) & (contact[:, 1:].max(-1) > 0.3)
            phase = np.stack(
                (~touched & ~lifted, touched & ~grasp & ~lifted, grasp & ~lifted, lifted), -1
            ).astype(np.float32)
            out = cache / split / (name.replace("/", "__") + ".npz")
            out.parent.mkdir(parents=True, exist_ok=True)
            # Retargeting penetration is reported, not removed or fitted by the WM.
            from ..envs.physics import HandObjectEnv

            env = HandObjectEnv(objdir / "scene.xml")
            clearance = np.array(
                [env.reset_clearance(torch.tensor(x), hand_only=True) for x in s], np.float32
            )
            env.close()
            derived = derive_reference(
                dict(
                    version=CACHE_VERSION,
                    states=s,
                    anchors=anchors,
                    contacts=contact,
                    phase=phase,
                    clearance=clearance,
                    object_id=oid,
                    dt=cfg.dt,
                    source=name,
                    source_start=d["source_start"],
                    world_T_camera=d["world_T_camera"],
                ),
                objdir / "scene.xml",
                cfg.dt,
            )
            np.savez_compressed(out, **derived)
            report = dict(
                name=name,
                path=str(out),
                object_id=oid,
                frames=len(s),
                penetration_fraction=float((clearance < -0.001).mean()),
                max_penetration=float(max(0, -clearance.min())),
                table=d["table_stats"],
            )
            reports.append(report)
            print(json.dumps(report), flush=True)
        except (ValueError, FileNotFoundError) as e:
            reports.append(dict(name=name, error=str(e)))
            print(f"{name}: {e}", flush=True)
    (cache / f"prepare_{split}.json").write_text(json.dumps(reports, indent=2))
    if not any("path" in r for r in reports):
        raise RuntimeError("no clips prepared; see prepare report")
    return reports
