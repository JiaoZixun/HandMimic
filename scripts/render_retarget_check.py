"""Render saved free-object diagnostic states alongside kinematic retarget poses."""

import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from handmimic.envs.physics import HandObjectEnv
from handmimic.models import state as st


def render(root, cache):
    report = json.loads((root / "report.json").read_text())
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
    args = parser.parse_args()
    render(args.evaluation, args.cache)
