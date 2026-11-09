"""Render logged evaluation states beside the full retarget reference; never re-simulate."""

from pathlib import Path
import json
import os
import numpy as np
from .data import Library, sha256
from .core import Kinematics
from ..robot import JOINT_NAMES


def visualize(cfg, evaluation, output, width=640, height=560, fps=10):
    # EGL sees physical devices; CUDA is separately isolated by the launcher.
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "1")
    os.environ.setdefault(
        "__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
    )
    import mujoco
    import torch
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont

    evaluation, output = Path(evaluation), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = json.loads((evaluation / "report.json").read_text())
    if report["status"] != "completed":
        raise ValueError("visualization requires a completed evaluation")
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 18)
    small = ImageFont.truetype(font_path, 15)
    title_font = ImageFont.truetype(font_path, 23)
    entries = []
    for split in ("train", "test"):
        row = min(report["splits"][split]["clips"], key=lambda r: r["source"])
        name = row["source"].replace("/", "__")
        trajectory = evaluation / split / (name + ".npz")
        with np.load(trajectory, allow_pickle=False) as d:
            actual, dt = d["states"].copy(), float(d["dt"])
        lib = Library(cfg, split, device="cpu")
        ci = lib.sources.index(row["source"])
        start, length = int(lib.starts[ci]), int(lib.lengths[ci])
        reference = lib.states[start : start + length].numpy()
        if len(actual) != row["executed_steps"] + 1:
            raise ValueError("logged trajectory must contain reset and every post-step state")
        model = mujoco.MjModel.from_xml_path(str((evaluation / "tracking_scene.xml").resolve()))
        model.vis.global_.offwidth, model.vis.global_.offheight = width, height
        # A large world table is retained for context; robot color labels are visual only.
        robot_geoms = model.geom_bodyid != 0
        model.geom_rgba[robot_geoms, :3] = [0.72, 0.78, 0.84]
        model.geom_rgba[~robot_geoms] = [0.22, 0.25, 0.29, 1.0]
        model.vis.headlight.ambient[:] = 0.5
        model.vis.headlight.diffuse[:] = 0.8
        jq = [model.jnt_qposadr[model.joint(n).id] for n in JOINT_NAMES]
        jd = [model.jnt_dofadr[model.joint(n).id] for n in JOINT_NAMES]
        data = [mujoco.MjData(model), mujoco.MjData(model)]
        renderer = mujoco.Renderer(model, height=height, width=width)
        positions = np.concatenate(
            (
                lib.bodies[0][start : start + length].reshape(-1, 3).numpy(),
                Kinematics()(torch.tensor(actual))[0].reshape(-1, 3).numpy(),
            )
        )
        lo, hi = positions.min(0), positions.max(0)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = (lo + hi) / 2
        camera.distance = max(0.5, float(np.linalg.norm(hi - lo)) * 1.55)
        camera.azimuth, camera.elevation = 130, -24
        video = output / (split + "_reference_vs_policy.mp4")
        preview = output / (split + "_preview.jpg")
        storyboard = output / (split + "_storyboard.jpg")
        # Show reset, all executed states (including terminal), then freeze the policy
        # while the reference continues. Tail is explicitly marked and is not execution.
        total = max(length, len(actual)) + fps
        keyframes = sorted({0, row["executed_steps"], total // 2, total - 1})
        contact_sheet = []
        try:
            with imageio.get_writer(
                video, fps=fps, codec="libx264", quality=8, macro_block_size=16
            ) as writer:
                for t in range(total):
                    rt, at = min(t, length - 1), min(t, len(actual) - 1)
                    panels = []
                    for d, s in zip(data, (reference[rt], actual[at])):
                        d.qpos[:7], d.qpos[jq] = s[:7], s[7:19]
                        d.qvel[:6], d.qvel[jd] = s[19:25], s[25:37]
                        mujoco.mj_forward(model, d)
                        renderer.update_scene(d, camera=camera)
                        panels.append(renderer.render().copy())
                    canvas = Image.new("RGB", (width * 2, height + 160), (17, 22, 30))
                    canvas.paste(Image.fromarray(np.concatenate(panels, 1)), (0, 98))
                    draw = ImageDraw.Draw(canvas)
                    draw.text(
                        (18, 10),
                        f"{split.upper()} | original SuperMimic | iteration {report['training_iteration']}",
                        font=title_font,
                        fill="white",
                    )
                    draw.text((18, 43), row["source"], font=small, fill=(190, 201, 214))
                    draw.text(
                        (18, 70), "Retarget reference (kinematics)", font=font, fill=(105, 193, 255)
                    )
                    draw.text(
                        (width + 18, 70),
                        "Evaluated policy (logged physics)",
                        font=font,
                        fill=(255, 196, 102),
                    )
                    bottom = height + 105
                    draw.rectangle((0, bottom - 8, width * 2, height + 160), fill=(17, 22, 30))
                    draw.text(
                        (18, bottom),
                        f"Reference t={rt * dt:.2f}s / {(length - 1) * dt:.2f}s | playback {dt * fps:.1f}x",
                        font=small,
                        fill="white",
                    )
                    stopped = t >= len(actual) - 1 and row["failed"]
                    status = (
                        f"TERMINATED: {row['failure_reason']} at {row['executed_steps'] * dt:.2f}s | pose frozen"
                        if stopped
                        else f"Executed t={at * dt:.2f}s | no simulated frames added"
                    )
                    draw.text(
                        (width + 18, bottom),
                        status,
                        font=small,
                        fill=(255, 120, 120) if stopped else (232, 235, 240),
                    )
                    draw.text(
                        (18, bottom + 25),
                        f"Full-motion normalized return: {row['normalized_return']:.6f} | executed {row['executed_steps']} steps",
                        font=small,
                        fill=(190, 201, 214),
                    )
                    draw.text(
                        (width + 18, bottom + 25),
                        "Same fixed camera and time axis | reference continues after termination",
                        font=small,
                        fill=(190, 201, 214),
                    )
                    writer.append_data(np.asarray(canvas))
                    if t in keyframes:
                        contact_sheet.append(canvas.resize((768, 432)))
                    if t == row["executed_steps"]:
                        canvas.save(preview, quality=94)
        finally:
            renderer.close()
        sheet = Image.new("RGB", (768 * 2, 432 * 2), (17, 22, 30))
        for i, im in enumerate(contact_sheet):
            sheet.paste(im, ((i % 2) * 768, (i // 2) * 432))
        sheet.save(storyboard, quality=94)
        entry = dict(
            split=split,
            source=row["source"],
            selection="lexicographically first source",
            video=str(video),
            preview=str(preview),
            storyboard=str(storyboard),
            video_frames=total,
            fps=fps,
            playback_speed=dt * fps,
            actual_executed_steps=row["executed_steps"],
            actual_seconds=row["executed_steps"] * dt,
            failure_reason=row["failure_reason"],
            normalized_return=row["normalized_return"],
            frozen_after_terminal=True,
            new_simulation_steps=0,
            trajectory_sha256=sha256(trajectory),
            video_sha256=sha256(video),
        )
        entries.append(entry)
        print(json.dumps(entry), flush=True)
    manifest = dict(
        checkpoint=report["checkpoint"],
        source_git_revision=report["git_revision"],
        visualizer_source_sha256=sha256(__file__),
        protocol="saved-state rendering, kinematic reference vs actual evaluation; no object/contact metrics",
        clips=entries,
    )
    (output / "visualization.json").write_text(json.dumps(manifest, indent=2))
    return manifest
