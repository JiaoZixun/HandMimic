"""Synchronized MANO HOI / URDF retarget / WM-controlled physics videos."""

from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
import yaml
from scipy.interpolate import interp1d
from .models import state as st
from .data.mano import decode, _ModelUnpickler


def mano_track(cfg, reference):
    with np.load(reference) as cached:
        name, start, dt = str(cached["source"]), int(cached["source_start"]), float(cached["dt"])
        transform = cached["world_T_camera"]
        count = len(cached["states"])
    root = Path(cfg.paths.dataset)
    seq = root / name
    meta = yaml.safe_load((seq / "meta.yml").read_text())
    with np.load(seq / "pose.npz") as source:
        pose = source["pose_m"][:, 0]
        obj = source["pose_y"][start, meta["ycb_grasp_ind"]]
    end = min(len(pose), int(np.ceil(start + (count - 1) * dt * 30)) + 1)
    pose = pose[start:end]
    if pose.shape[-1] != 51 or not np.isfinite(pose).all() or np.any(np.all(pose == 0, axis=-1)):
        raise ValueError("invalid MANO pose inside prepared reference interval")
    betas = yaml.safe_load(
        (root / "calibration" / f"mano_{meta['mano_calib'][0]}" / "mano.yml").read_text()
    )["betas"]
    model = Path("/data1/jiaozx/manopth/mano/models/MANO_RIGHT.pkl")
    vertices, joints = decode(model, "right", pose[:, :48], pose[:, 48:51], np.asarray(betas))
    with model.open("rb") as f:
        faces = np.asarray(_ModelUnpickler(f, encoding="latin1").load()["f"], dtype=np.int32)
    ext = yaml.full_load(
        (root / "calibration" / f"extrinsics_{meta['extrinsics']}" / "extrinsics.yml").read_text()
    )
    measured = []
    for frame in range(start, end):
        with np.load(seq / ext["master"] / f"labels_{frame:06d}.npz") as label:
            measured.append(label["joint_3d"][0])
    joint_error = float(np.linalg.norm(joints - np.asarray(measured), axis=-1).mean())
    if joint_error > 0.005:
        raise ValueError(
            f"MANO mesh/joint reconstruction disagrees with labels: {joint_error:.4f} m"
        )
    center = transform[:3, :3] @ obj[4:] + transform[:3, 3]
    center[2] = 0
    vertices = vertices @ transform[:3, :3].T + transform[:3, 3] - center
    vertices = interp1d(np.arange(len(vertices)) / 30.0, vertices, axis=0)(np.arange(count) * dt)
    return vertices, faces, dict(source=name, mano_joint_mean_error_m=joint_error, dt=dt)


def human_scene(scene, vertices, faces):
    import mujoco

    tree = ET.parse(scene)
    root = tree.getroot()
    for tag in ("actuator", "equality"):
        node = root.find(tag)
        if node is not None:
            root.remove(node)
    world = root.find("worldbody")
    for body in list(world.findall("body")):
        if body.attrib["name"] != "object":
            world.remove(body)
    ET.SubElement(
        root.find("asset"),
        "mesh",
        name="mano",
        vertex=" ".join(map(str, vertices.reshape(-1))),
        face=" ".join(map(str, faces.reshape(-1))),
    )
    ET.SubElement(
        world,
        "geom",
        name="mano",
        type="mesh",
        mesh="mano",
        contype="0",
        conaffinity="0",
        rgba="0.93 0.72 0.55 1",
    )
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def upload_mano_mesh(renderer, data, vertices, mesh_id, geom_id):
    """Upload world-space MANO vertices into this renderer's own GL context."""
    import mujoco

    model = renderer.model
    start, count = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
    rotation = data.geom_xmat[geom_id].reshape(3, 3)
    model.mesh_vert[start : start + count] = (vertices - data.geom_xpos[geom_id]) @ rotation
    # Every Renderer owns an independent OpenGL context. The previously rendered
    # panel can still be current; uploading there leaves MANO's visible mesh frozen.
    if renderer._gl_context is not None:
        renderer._gl_context.make_current()
    mujoco.mjr_uploadMesh(model, renderer._mjr_context, mesh_id)


def render_triptych(cfg, evaluation, output, width=512, height=480):
    import mujoco
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    from .envs.physics import HandObjectEnv

    evaluation, output = Path(evaluation), Path(output)
    report = json.loads((evaluation / "report.json").read_text())
    selected = report["clips"][0]  # Fixed first clip: do not choose by success.
    reference = Path(selected["clip"])
    with np.load(reference) as d:
        states, dt, oid = d["states"], float(d["dt"]), int(d["object_id"])
    with np.load(evaluation / "rollout_0000.npz") as d:
        actual, initial = d["states"], d["initial_state"]
        tasks = d["tasks"] if "tasks" in d else None
        weights = d["weights"] if "weights" in d else None
    # Cache includes t=0 followed by every executed post-step state.
    physics = np.concatenate((initial[None], actual))
    vertices, faces, meta = mano_track(cfg, reference)
    scene = Path(cfg.paths.cache) / "objects" / str(oid) / "scene.xml"
    env = HandObjectEnv(scene)
    robot_model = env.model
    human_model = human_scene(scene, vertices[0], faces)
    for model in (robot_model, human_model):
        model.geom_rgba[model.geom_bodyid == model.body("object").id] = [0.9, 0.55, 0.16, 1]
    robot_model.vis.global_.offwidth = width
    robot_model.vis.global_.offheight = height
    human_model.vis.global_.offwidth = width
    human_model.vis.global_.offheight = height
    renderers = [
        mujoco.Renderer(human_model, height, width),
        mujoco.Renderer(robot_model, height, width),
        mujoco.Renderer(robot_model, height, width),
    ]
    data = [mujoco.MjData(human_model), mujoco.MjData(robot_model), mujoco.MjData(robot_model)]
    mid = human_model.mesh("mano").id
    geom = human_model.geom("mano").id
    nvert = human_model.mesh_vertnum[mid]
    if nvert != vertices.shape[1]:
        raise ValueError("MuJoCo changed MANO topology during compilation")
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    points = np.concatenate((states[:, st.WP], states[:, st.OP], physics[:, st.OP]))
    cam.lookat[:] = (points.min(0) + points.max(0)) * 0.5
    cam.distance = max(0.65, float(np.linalg.norm(points.max(0) - points.min(0))) * 1.7)
    cam.azimuth, cam.elevation = 140, -28
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(output), fps=round(1 / dt), codec="libx264", macro_block_size=16
    )
    total_frames = max(len(states), len(physics))
    preview_frames = sorted({0, min(35, total_frames - 1), total_frames // 2, total_frames - 1})
    from .robot import InspireKinematics
    from .rotations import matrix, apply
    import torch

    fk = InspireKinematics()
    calibration = fk.enclosure_calibration()
    previews = []
    try:
        for t in range(total_frames):
            rt = min(t, len(states) - 1)
            human = data[0]
            human.qpos[:7] = states[rt, 37:44]
            mujoco.mj_forward(human_model, human)
            upload_mano_mesh(renderers[0], human, vertices[rt], mid, geom)
            panels = []
            for index, s in ((1, states[rt]), (2, physics[min(t, len(physics) - 1)])):
                d = data[index]
                d.qpos[:7], d.qpos[env.jq] = s[:7], s[st.Q]
                d.qpos[env.oq : env.oq + 7] = s[37:44]
                mujoco.mj_forward(robot_model, d)
            for index, (renderer, d) in enumerate(zip(renderers, data)):
                renderer.update_scene(d, cam)
                if index == 2:
                    x = torch.tensor(physics[min(t, len(physics) - 1)])[None]
                    pp, pq = fk.palm_pose(x[:, st.WP], x[:, st.WQ], x[:, st.Q])
                    center = pp + apply(pq, torch.tensor(calibration["center"])[None])
                    scene = renderer.scene
                    if scene.ngeom < scene.maxgeom:
                        mujoco.mjv_initGeom(
                            scene.geoms[scene.ngeom],
                            mujoco.mjtGeom.mjGEOM_BOX,
                            calibration["half_extent"].astype(np.float64),
                            center[0].numpy().astype(np.float64),
                            matrix(pq)[0].numpy().reshape(-1).astype(np.float64),
                            np.array([0.2, 0.8, 1.0, 0.16], np.float32),
                        )
                        scene.ngeom += 1
                panels.append(renderer.render().copy())
            img = Image.fromarray(np.concatenate(panels, axis=1))
            draw = ImageDraw.Draw(img)
            headings = [
                "Human HOI: MANO / kinematics",
                "Retarget: Inspire URDF / kinematics",
                "WM policy: physics / gravity + collisions",
            ]
            for index, title in enumerate(headings):
                draw.rectangle((index * width, 0, (index + 1) * width, 42), fill=(20, 20, 20))
                draw.text((index * width + 8, 8), title, fill="white")
                draw.text(
                    (index * width + 8, 25),
                    f"{report['split']}  t={(rt if index < 2 else min(t, len(physics) - 1)) * dt:.2f}s",
                    fill="white",
                )
            if selected["failed"] and t >= len(physics) - 1:
                draw.rectangle((2 * width, height - 35, 3 * width, height), fill=(130, 0, 0))
                draw.text(
                    (2 * width + 8, height - 24),
                    f"FAILED at {(len(physics) - 1) * dt:.2f}s; pose held",
                    fill="white",
                )
            else:
                events = selected.get("events", {})
                current = [k for k, v in events.items() if v <= min(t, len(physics) - 1) * dt]
                event = current[-1] if current else "approach"
                draw.rectangle((2 * width, height - 118, 3 * width, height), fill=(20, 20, 20))
                draw.text(
                    (2 * width + 8, height - 112),
                    f"Physics executed: {min(t, len(physics) - 1) * dt:.2f}s / {(len(physics) - 1) * dt:.2f}s",
                    fill="white",
                )
                draw.text((2 * width + 8, height - 96), f"Event: {event}", fill="white")
                if tasks is not None and t:
                    clock = float(tasks[min(t - 1, len(tasks) - 1), 2]) * dt
                    draw.text(
                        (2 * width + 8, height - 80),
                        f"Object reference clock: {clock:.2f}s",
                        fill="white",
                    )
                if weights is not None and t:
                    colors = ((90, 180, 255), (255, 180, 60), (80, 220, 130))
                    for j, name in enumerate(("A", "G", "C")):
                        draw.text((2 * width + 8 + j * 65, height - 57), name, fill=colors[j])
                        stop = min(t, len(weights))
                        xy = [
                            (
                                2 * width + 8 + k / max(1, len(weights) - 1) * (width - 16),
                                height - 5 - weights[k, j] * 35,
                            )
                            for k in range(stop)
                        ]
                        if len(xy) > 1:
                            draw.line(xy, fill=colors[j], width=2)
            if t >= len(states):
                draw.text((8, 48), "Reference ended; physical hold continues", fill="white")
                draw.text((width + 8, 48), "Reference ended; physical hold continues", fill="white")
            writer.append_data(np.asarray(img))
            if t in preview_frames:
                previews.append(np.asarray(img).copy())
            if t == min(35, len(states) - 1):
                img.save(output.with_suffix(".png"))
    finally:
        writer.close()
        for renderer in renderers:
            renderer.close()
        env.close()
    preview_path = output.with_name(output.stem + "_timeline.png")
    Image.fromarray(np.concatenate(previews, axis=0)).save(preview_path)
    meta.update(
        split=report["split"],
        clip=str(reference),
        frames=total_frames,
        physics_frames=len(physics),
        physics_executed_seconds=(len(physics) - 1) * dt,
        events=selected.get("events", {}),
        task_weights=weights is not None,
        palm_region_calibration="URDF open/half/closed FK",
        failed=selected["failed"],
        output=str(output),
        preview=str(preview_path),
        preview_frame_indices=preview_frames,
        mano_mesh_upload="renderer-owned OpenGL context, updated every frame",
        panels=headings,
        third_panel="Actual MuJoCo rollout controlled by WM-trained policy; not direct WM state playback",
    )
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return meta
