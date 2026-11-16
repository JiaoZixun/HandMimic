#!/usr/bin/env python3
"""Validate saved labels/videos and exercise the standalone viewer in Chrome."""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import argparse
import asyncio
import base64
import json
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import sys
import urllib.request
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from handmimic.data.functional_contact import CONTACT_SCHEMA


async def browser_check(config, report, output):
    import websockets

    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if chrome is None:
        raise RuntimeError("Chrome/Chromium not available for requested browser check")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    results = []
    with tempfile.TemporaryDirectory(prefix="hm-contact-chrome-") as profile:
        browser_log = (output / "browser_cdp.log").open("w")
        process = subprocess.Popen([chrome, "--headless", "--no-sandbox", "--disable-dev-shm-usage",
                                    "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                                    "--allow-file-access-from-files", "--remote-allow-origins=*",
                                    f"--remote-debugging-port={port}", f"--user-data-dir={profile}",
                                    "--window-size=1920,1300", "about:blank"],
                                   stdout=subprocess.DEVNULL, stderr=browser_log)
        try:
            pages = None
            for _ in range(100):
                try:
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    with opener.open(f"http://127.0.0.1:{port}/json", timeout=1) as response:
                        pages = json.load(response)
                    break
                except OSError:
                    await asyncio.sleep(.1)
            if pages is None:
                raise RuntimeError("Chrome debugging endpoint did not start")
            page = next(p for p in pages if p["type"] == "page")
            async with websockets.connect(page["webSocketDebuggerUrl"], max_size=32*1024*1024,
                                          origin="http://localhost", proxy=None) as websocket:
                number = 0
                errors = []

                async def call(method, params=None):
                    nonlocal number
                    number += 1
                    await websocket.send(json.dumps(dict(id=number, method=method, params=params or {})))
                    while True:
                        reply = json.loads(await websocket.recv())
                        if reply.get("method") == "Runtime.exceptionThrown":
                            errors.append(reply["params"])
                        if reply.get("id") == number:
                            if "error" in reply:
                                raise RuntimeError(reply["error"])
                            return reply.get("result", {})

                async def evaluate(expression):
                    result = await call("Runtime.evaluate", dict(expression=expression,
                                        returnByValue=True, awaitPromise=True))
                    if "exceptionDetails" in result:
                        raise RuntimeError(result["exceptionDetails"])
                    return result["result"].get("value")

                await call("Runtime.enable")
                await call("Page.enable")
                for source in config["visualize_sources"]:
                    key = source.split("/")[-1]
                    await call("Page.navigate", dict(url=(output / f"{key}.html").absolute().as_uri()))
                    ready = False
                    for _ in range(200):
                        status = await evaluate("document.getElementById('status')?.textContent || ''")
                        if "8 种形态同步" in status:
                            ready = True
                            break
                        if "加载失败" in status:
                            raise RuntimeError(status)
                        await asyncio.sleep(.1)
                    if not ready:
                        raise RuntimeError(f"Viewer did not load: {source}; {status}; {errors}")
                    info = await evaluate("({hands:scene.hands.length,frames:DATA.frames.length,webgl:!!gl,labels:document.querySelectorAll('.region').length})")
                    assert info["hands"] == 8 and info["webgl"] and info["labels"] > 0, info
                    fit = await evaluate("(()=>{for(let t=0;t<DATA.frames.length;t++){let center=DATA.centers[t],radius=DATA.radii[t];for(let hand of scene.hands){let points=worldVertices(hand,t);for(let i=0;i<points.length;i+=3){if(Math.hypot(points[i]-center[0],points[i+1]-center[1],points[i+2]-center[2])>radius*1.0001)return false;}}}return true;})()")
                    assert fit, "shared camera does not contain every hand over the sequence"
                    await evaluate("$('region').value='0';$('mode').value='partition';$('objectMode').value='target';$('showHand').checked=false;render();")
                    assert await evaluate("Array.from(objectColors(scene.hands[1],0)).every(Number.isFinite)")
                    await evaluate("$('showHand').checked=true;$('region').value='-1';$('mode').value='contact';$('objectMode').value='actual';yaw=.18;pitch=-.12;frame=Math.floor(DATA.frames.length/2);$('time').value=frame;render();")
                    for side in range(4):
                        assert await evaluate(f"$('side').value='{side}';render();scene.hands.every(h=>Array.from(objectColors(h,0)).every(Number.isFinite)&&Array.from(handColors(h,0)).every(Number.isFinite))")
                    await evaluate("$('side').value='0';render();")
                    await evaluate("new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))")
                    screenshot = await call("Page.captureScreenshot", dict(format="png"))
                    (output / f"{key}_browser.png").write_bytes(base64.b64decode(screenshot["data"]))
                    start_frame = await evaluate("frame")
                    await evaluate("$('play').click()")
                    await asyncio.sleep(.35)
                    await evaluate("$('play').click()")
                    end_frame = await evaluate("frame")
                    assert start_frame != end_frame, "playback did not advance"
                    results.append(dict(source=source, **info, playback_advanced=True,
                                        object_target_toggle=True, region_toggle=True, camera_changed=True,
                                        all_frames_fit_shared_camera=fit))
                    results[-1]["surface_side_toggle"] = True
                if errors:
                    raise RuntimeError(errors)
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            browser_log.close()
    return results


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", default="configs/functional_contact_002.yaml")
    parser.add_argument("--browser", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    output = Path(config["output"])
    report = json.loads((output / "report.json").read_text())
    assert report["schema_version"] == CONTACT_SCHEMA
    checks = dict(schema_version=CONTACT_SCHEMA, surface_zones={},
                  clips=len(report["clips"]), frames=0, hand_tracks=0, videos=[], browser=[],
                  observed_limit_violation=0.0, observed_mimic_residual=0.0)
    side_mass = {name: np.zeros(3, np.float64) for name in ("mano", *config["hands"])}
    surface_match = {}
    rules = {}
    for name, spec in config["hands"].items():
        if name == "aero":
            urdf = output / "aero_kinematic/aero.urdf"
        else:
            external = Path(config["dex_retargeting"])
            retarget = yaml.safe_load((external / "src/dex_retargeting/configs/offline" / spec["config"]).read_text())
            urdf = external / "assets/robots/hands" / retarget["retargeting"]["urdf_path"]
        rules[name] = ET.parse(urdf).getroot().findall("joint")
    for name in ("mano", *config["hands"]):
        with np.load(output / "surfaces" / f"{name}.npz") as surface:
            assert str(surface["schema_version"]) == CONTACT_SCHEMA
            weights = surface["partition"]
            assert weights.shape[-1] == 18 and weights.min() >= 0
            np.testing.assert_allclose(weights.sum(-1), 1, atol=1e-5)
            sides = surface["side_weights"]
            np.testing.assert_allclose(sides.sum(-1), 1, atol=1e-5)
            assert sides.min() >= 0
            assert not np.any((sides[:, 0] > 0) & (sides[:, 2] > 0))
            full = surface["surface_partition"].reshape(-1, 18, 3)
            np.testing.assert_allclose(full, weights[..., None]*sides[:, None, :], atol=1e-6)
            assert np.count_nonzero(sides[:, 0] > .9) > 0
            assert np.count_nonzero(sides[:, 2] > .9) > 0
            supported = np.ones(18, bool) if name == "mano" else surface["support_mask"]
            assert (full.sum(0) > 1e-5).sum() == 3*supported.sum()
            checks["surface_zones"][name] = dict(
                supported_regions=int(supported.sum()),
                supported_surface_channels=int(3*supported.sum()),
                vertex_side_mass_fraction=sides.mean(0).tolist())
            if name != "mano":
                np.testing.assert_allclose(surface["sample_partition"].sum(-1), 1, atol=1e-5)
                sample_sides = surface["sample_side_weights"]
                np.testing.assert_allclose(sample_sides.sum(-1), 1, atol=1e-5)
                np.testing.assert_allclose(surface["sample_surface_partition"].reshape(-1, 18, 3),
                                           surface["sample_partition"][..., None]*sample_sides[:, None, :], atol=1e-6)
                checks["surface_zones"][name]["sample_area_side_fraction"] = sample_sides.mean(0).tolist()
                assert np.max(weights[:, ~surface["support_mask"]], initial=0) == 0
    for clip in report["clips"]:
        directory = output / "sequences" / clip["source"].split("/")[-1]
        count = clip["frames"]
        checks["frames"] += count
        with np.load(directory / "mano.npz") as mano:
            assert mano["vertices"].shape == (count, 778, 3)
            for prefix in ("", "sample_"):
                partition = mano[f"{prefix}partition"]
                sides = mano[f"{prefix}side_weights"]
                assert partition.min() >= 0 and sides.min() >= 0
                np.testing.assert_allclose(partition.sum(-1), 1, atol=1e-5)
                np.testing.assert_allclose(sides.sum(-1), 1, atol=1e-5)
                assert not np.any((sides[:, 0] > 0) & (sides[:, 2] > 0))
                np.testing.assert_allclose(mano[f"{prefix}surface_partition"].reshape(-1, 18, 3),
                                           partition[..., None]*sides[:, None, :], atol=1e-6)
            target_surface = mano["object_surface_field"]
            frames = mano["source_frames"]
            assert np.all(np.diff(frames) == 1)
            for name in ("mano", *config["hands"]):
                with np.load(directory / f"{name}.npz") as data:
                    assert str(data["schema_version"]) == CONTACT_SCHEMA
                    field = data["object_field"]
                    assert field.shape == (count, config["object_samples"], 18)
                    assert np.isfinite(field).all() and field.min() >= 0 and field.max() <= 1
                    surface_field = data["object_surface_field"]
                    assert surface_field.shape == (count, config["object_samples"], 54)
                    assert np.isfinite(surface_field).all() and surface_field.min() >= 0 and surface_field.max() <= 1
                    side_mass[name] += surface_field.reshape(count, -1, 18, 3).sum((0, 1, 2), dtype=np.float64)
                    np.testing.assert_array_equal(field, surface_field.reshape(count, -1, 18, 3)[..., 0])
                    with np.load(output / "surfaces" / f"{name}.npz") as surface:
                        side_weights = data["side_weights"] if name == "mano" else surface["side_weights"]
                        np.testing.assert_allclose(data["vertex_grasp_contact"],
                                                   data["vertex_contact"]*side_weights[None, :, 0], atol=1e-6)
                        assert np.max(data["vertex_grasp_contact"][:, side_weights[:, 0] == 0], initial=0) == 0
                    assert np.array_equal(data["source_frames"], frames)
                    if name != "mano":
                        # Match complete anatomical identities, retaining P/L/D.
                        matched = surface_match.setdefault(name, {}).setdefault(
                            clip["split"], dict(intersection=np.zeros((18, 3), np.float64),
                                                union=np.zeros((18, 3), np.float64)))
                        matched["intersection"] += np.minimum(target_surface, surface_field).sum(
                            (0, 1), dtype=np.float64).reshape(18, 3)
                        matched["union"] += np.maximum(target_surface, surface_field).sum(
                            (0, 1), dtype=np.float64).reshape(18, 3)
                        assert np.max(np.abs(field[..., ~data["support_mask"]]), initial=0) == 0
                        assert np.max(np.abs(surface_field.reshape(count, -1, 18, 3)[..., ~data["support_mask"], :]), initial=0) == 0
                        assert float(data["max_limit_violation"]) < 1e-6
                        assert float(data["max_mimic_error"]) < 1e-6
                        assert len(data["qpos"]) == count
                        with np.load(output / "surfaces" / f"{name}.npz") as surface:
                            joint_names = list(surface["joint_names"])
                        qpos = data["qpos"].astype(np.float64)
                        for joint in rules[name]:
                            if joint.attrib["name"] not in joint_names:
                                continue
                            i = joint_names.index(joint.attrib["name"])
                            limit = joint.find("limit")
                            if limit is not None and "lower" in limit.attrib and "upper" in limit.attrib:
                                violation = float(max(0, (float(limit.attrib["lower"])-qpos[:, i]).max(),
                                                      (qpos[:, i]-float(limit.attrib["upper"])).max()))
                                checks["observed_limit_violation"] = max(checks["observed_limit_violation"], violation)
                                assert violation < 1e-6, (name, joint.attrib["name"], violation)
                            mimic = joint.find("mimic")
                            if mimic is not None:
                                parent = joint_names.index(mimic.attrib["joint"])
                                expected = qpos[:, parent]*float(mimic.attrib.get("multiplier", 1))+float(mimic.attrib.get("offset", 0))
                                residual = float(np.abs(qpos[:, i]-expected).max())
                                checks["observed_mimic_residual"] = max(checks["observed_mimic_residual"], residual)
                                assert residual < 1e-6, (name, joint.attrib["name"], residual)
                        checks["hand_tracks"] += 1
    for source in config["visualize_sources"]:
        key = source.split("/")[-1]
        clip = next(c for c in report["clips"] if c["source"] == source)
        expected = len(range(0, clip["frames"], 3))
        video = cv2.VideoCapture(str(output / f"{key}_contact.mp4"))
        total, fps = int(video.get(cv2.CAP_PROP_FRAME_COUNT)), video.get(cv2.CAP_PROP_FPS)
        decoded = 0
        while True:
            valid, frame = video.read()
            if not valid:
                break
            assert frame.shape == (720, 1600, 3) and frame.std() > 5
            decoded += 1
        video.release()
        assert total == decoded == expected and fps == 10
        for suffix in ("contact", "partitions", "object_regions", "last_contact"):
            image = cv2.imread(str(output / f"{key}_{suffix}.png"))
            assert image is not None and image.std() > 5
        assert (output / f"{key}.html").is_file()
        checks["videos"].append(dict(source=source, frames=total, fps=fps, all_frames_decoded=True))
    if args.browser:
        checks["browser"] = asyncio.run(browser_check(config, report, output))
    checks["object_evidence_side_fraction"] = {
        name: (mass/max(mass.sum(), 1e-12)).tolist() for name, mass in side_mass.items()}
    checks["supported_surface_match"] = {}
    for name, splits in surface_match.items():
        with np.load(output / "surfaces" / f"{name}.npz") as surface:
            support = surface["support_mask"]
        checks["supported_surface_match"][name] = {}
        for split, matched in splits.items():
            intersection = matched["intersection"][support].sum(0)
            union = matched["union"][support].sum(0)
            checks["supported_surface_match"][name][split] = dict(
                micro_iou=float(intersection.sum()/max(union.sum(), 1e-12)),
                side_micro_iou=(intersection/union.clip(1e-12)).tolist())
    checks["palmar_only_verified"] = True
    (output / "validation.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
