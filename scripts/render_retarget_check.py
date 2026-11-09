"""Render saved free-object diagnostic states alongside kinematic retarget poses."""

import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from handmimic.envs.physics import HandObjectEnv
from handmimic.models import state as st


def render_reverse(root, cache, report, playback_rate):
    """Every video is rendered from newly simulated states, in increasing physics time."""
    videos = []
    for clip in report["clips"]:
        with np.load(root / clip["rollout"]) as saved:
            states, reference = saved["states"], saved["reference"]
            frames, clearance = saved["source_frames"], saved["clearance"]
            support = saved["hand_support_ratio"]
        env = HandObjectEnv(cache / "objects" / str(clip["object_id"]) / "scene.xml")
        model = env.model
        model.vis.global_.offwidth = model.vis.global_.offheight = 480
        model.geom_rgba[model.geom_bodyid != env.obj, :3] = [0.65, 0.70, 0.76]
        model.geom_rgba[model.geom_bodyid == env.obj] = [0.95, 0.55, 0.12, 1]
        renderer = mujoco.Renderer(model, height=480, width=480)
        data = mujoco.MjData(model)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.azimuth, camera.elevation = 125, -25
        points = np.concatenate([reference[:, :3], reference[:, 37:40], states[:, :3], states[:, 37:40]])
        camera.lookat[:] = (points.min(0) + points.max(0)) / 2
        camera.distance = max(0.65, float(np.ptp(points, axis=0).max()) * 1.7)
        path = root / f"{Path(clip['rollout']).stem}__{playback_rate:g}x.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 playback_rate / clip["dt"], (960, 480))
        if not writer.isOpened():
            raise RuntimeError(f"cannot write {path}")
        try:
            for step, (actual, ref, frame) in enumerate(zip(states, reference, frames)):
                if frame >= clip["phases"]["transport"]["start_frame"]:
                    phase = "3 Transport"
                elif frame >= clip["phases"]["grasp"]["start_frame"]:
                    phase = "2 Grasp / release"
                else:
                    phase = "1 Approach / withdraw"
                panels = []
                for side, state in enumerate((ref, actual)):
                    mujoco.mj_resetData(model, data)
                    data.qpos[:7], data.qpos[env.jq] = state[:7], state[st.Q]
                    data.qpos[env.oq:env.oq + 7] = state[37:44]
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera)
                    panel = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                    cv2.rectangle(panel, (0, 0), (480, 100), (28, 28, 28), -1)
                    title = "Kinematic target (object observed)" if side == 0 else "Free object: new physics simulation"
                    order = ("N-1, N-2, ..., 0" if clip["protocol"] == "reverse_full"
                             else f"Last pose held for {clip['observation_duration_s']:g} seconds")
                    lines = [title, f"{phase} | source frame {frame}",
                             f"Physics t={step * clip['dt']:.2f}s | playback {playback_rate:g}x", order]
                    for line, y in zip(lines, (21, 44, 67, 89)):
                        cv2.putText(panel, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.46, (245, 245, 245), 1, cv2.LINE_AA)
                    if side == 1:
                        cv2.rectangle(panel, (0, 434), (480, 480), (28, 28, 28), -1)
                        load = f"Clearance {clearance[step] * 1000:.0f} mm | upward hand load {support[step]:.2f} x weight"
                        cv2.putText(panel, load, (10, 451), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.38, (245, 245, 245), 1, cv2.LINE_AA)
                        dropped = clip["time_to_drop_s"]
                        label = f"Drop starts t={dropped:.2f}s (slip + support loss)" if dropped is not None else "No sustained drop observed in this rollout"
                        cv2.putText(panel, label, (10, 473), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.38, (80, 210, 250), 1, cv2.LINE_AA)
                    panels.append(panel)
                combined = np.concatenate(panels, 1)
                writer.write(combined)
                if step == min(len(states) - 1, 25):
                    cv2.imwrite(str(path.with_suffix(".jpg")), combined)
        finally:
            writer.release()
            renderer.close()
            env.close()
        videos.append(str(path))
        print(path, flush=True)
    (root / "videos.json").write_text(json.dumps(videos, indent=2) + "\n")


def render(root, cache, playback_rate=1.0):
    report = json.loads((root / "report.json").read_text())
    if report["protocol"].get("direction") == "reverse":
        return render_reverse(root, cache, report, playback_rate)
    # Fixed first sequence plus all transport-only episodes that maintained contact/clearance.
    sources = [report["clips"][0]["source"]]
    for clip in report["clips"]:
        if clip["protocol"] != "transport_only":
            continue
        with np.load(root / clip["rollout"]) as data:
            if data["carried"][data["transport_mask"]].all():
                sources.append(clip["source"])
    videos = []
    for source in dict.fromkeys(sources):
        entries = {c["protocol"]: c for c in report["clips"] if c["source"] == source}
        clip = entries["full"]
        with np.load(clip["reference"]) as data:
            reference = data["states"]
        with np.load(root / entries["full"]["rollout"]) as data:
            full = data["states"]
        with np.load(root / entries["transport_only"]["rollout"]) as data:
            transport = data["states"]
        env = HandObjectEnv(cache / "objects" / str(clip["object_id"]) / "scene.xml")
        model = env.model
        model.vis.global_.offwidth = 480
        model.vis.global_.offheight = 480
        model.geom_rgba[model.geom_bodyid == env.obj] = [0.95, 0.55, 0.12, 1]
        renderer = mujoco.Renderer(model, height=480, width=480)
        data = mujoco.MjData(model)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.azimuth, camera.elevation = 125, -25
        points = np.concatenate([reference[:, :3], reference[:, 37:40],
                                 full[:, 37:40], transport[:, 37:40]])
        camera.lookat[:] = (points.min(0) + points.max(0)) / 2
        camera.distance = max(0.65, float(np.ptp(points, axis=0).max()) * 1.7)
        start = clip["phases"]["transport"]["start_frame"]
        touch = clip["phases"]["grasp"]["start_frame"]
        path = root / f"{clip['split']}__{Path(clip['reference']).stem}__comparison.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 1 / clip["dt"], (1440, 480))
        if not writer.isOpened():
            raise RuntimeError(f"cannot write {path}")
        try:
            for frame in range(len(reference)):
                phase = "1 Approach" if frame < touch else "2 Grasp" if frame < start else "3 Transport"
                reset = transport[min(frame - start, len(transport) - 1)] if frame >= start else None
                panels = []
                for index, (state, title) in enumerate([
                    (reference[frame], "Retarget reference (kinematic)"),
                    (full[min(frame, len(full) - 1)], "Free object: full replay"),
                    (reset, "Free object: stage 3 reset"),
                ]):
                    if state is None:
                        panel = np.full((480, 480, 3), 35, np.uint8)
                        cv2.putText(panel, "Starts at transport boundary", (20, 230),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
                    else:
                        mujoco.mj_resetData(model, data)
                        data.qpos[:7], data.qpos[env.jq] = state[:7], state[st.Q]
                        data.qpos[env.oq:env.oq + 7] = state[37:44]
                        mujoco.mj_forward(model, data)
                        renderer.update_scene(data, camera)
                        panel = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                    cv2.rectangle(panel, (0, 0), (480, 78), (28, 28, 28), -1)
                    lines = [title, f"{phase} | frame {frame} | {frame * clip['dt']:.2f}s",
                             "OBJECT POSE IS OBSERVED, NOT SIMULATED" if index == 0
                             else "OBJECT: GRAVITY + CONTACT ONLY"]
                    for line, y, scale in zip(lines, (24, 48, 69), (0.53, 0.48, 0.38)):
                        cv2.putText(panel, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                                    scale, (245, 245, 245), 1, cv2.LINE_AA)
                    panels.append(panel)
                combined = np.concatenate(panels, 1)
                writer.write(combined)
                if frame == min(len(reference) - 1, start + max(1, (len(reference) - start) // 2)):
                    cv2.imwrite(str(path.with_suffix(".jpg")), combined)
        finally:
            writer.release()
            renderer.close()
            env.close()
        videos.append(str(path))
        print(path, flush=True)
    (root / "videos.json").write_text(json.dumps(videos, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/dexycb"))
    parser.add_argument("--playback-rate", type=float, default=1.0)
    args = parser.parse_args()
    render(args.evaluation, args.cache, args.playback_rate)
