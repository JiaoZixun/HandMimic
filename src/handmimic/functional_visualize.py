"""Offline RGB boards/video and standalone WebGL inspection of soft contact labels."""

import base64
import gzip
import json
from pathlib import Path

import cv2
import numpy as np
from numba import njit

from .data.functional_contact import COLORS, FINGERS, CONTACT_SCHEMA
from .data.morphology import transform
from .data.retarget import recipe


@njit(cache=True)
def _raster(image, depth, positions, faces, colors, boundary):
    height, width = depth.shape
    for fi in range(len(faces)):
        ids = faces[fi]
        a, b, c = positions[ids[0]], positions[ids[1]], positions[ids[2]]
        denominator = (b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(denominator) < 1e-8:
            continue
        x0 = max(0, int(np.floor(min(a[0], b[0], c[0]))))
        x1 = min(width-1, int(np.ceil(max(a[0], b[0], c[0]))))
        y0 = max(0, int(np.floor(min(a[1], b[1], c[1]))))
        y1 = min(height-1, int(np.ceil(max(a[1], b[1], c[1]))))
        for y in range(y0, y1+1):
            for x in range(x0, x1+1):
                u = ((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/denominator
                v = ((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/denominator
                w = 1-u-v
                if min(u, v, w) < 0:
                    continue
                z = u*a[2]+v*b[2]+w*c[2]
                if z <= depth[y, x]:
                    continue
                depth[y, x] = z
                band = abs(u*boundary[fi, 0]+v*boundary[fi, 1]+w*boundary[fi, 2])
                shade = .30 if band < .035 else 1.0
                for channel in range(3):
                    value = u*colors[ids[0], channel]+v*colors[ids[1], channel]+w*colors[ids[2], channel]
                    image[y, x, channel] = min(255, max(0, int(value*shade)))


def _boundaries(partition, faces):
    average = partition[faces].mean(1)
    pair = np.argsort(average, axis=1)[:, -2:]
    out = np.empty((len(faces), 3), np.float32)
    for j in range(3):
        out[:, j] = partition[faces[:, j], pair[:, 1]]-partition[faces[:, j], pair[:, 0]]
    return out


def text(image, value, xy, scale=.55, color=(35, 39, 47)):
    cv2.putText(image, str(value), xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def color_surface(partition, contact=None, field=None, sides=None):
    if field is not None:
        strength = field.max(-1)
        color = field @ COLORS / field.sum(-1, keepdims=True).clip(1e-8)
        return ((1-strength[:, None])*np.array([217, 222, 229]) + strength[:, None]*color*255).astype(np.float32)
    color = partition @ COLORS
    if sides is not None:
        # Retain anatomical identity while making the dorsal surface unmistakable.
        color = (sides[:, :1]*color + sides[:, 1:2]*(.65*color+.35*np.array([.9, .65, .2]))
                 + sides[:, 2:3]*(.15*color+.85*np.array([.25, .28, .34])))
    if contact is None:
        return (color*255).astype(np.float32)
    return ((1-contact[:, None])*np.array([220, 224, 231]) + contact[:, None]*color*255).astype(np.float32)


def project(vertices, basis, center, scale, width, height):
    coordinates = (vertices-center) @ basis
    return np.c_[width/2+coordinates[:, 0]*scale,
                 height*.55-coordinates[:, 1]*scale, coordinates[:, 2]].astype(np.float32)


def render_panel(vertices, faces, partition, basis, center, width=500, height=460,
                 contact=None, object_data=None, labels=False, scale=None, sides=None):
    image = np.full((height, width, 3), 249, np.uint8)
    depth = np.full((height, width), -1e10, np.float32)
    if scale is None:
        p = (vertices-center) @ basis
        extent = max(np.ptp(p[:, 0]), np.ptp(p[:, 1]), .18)
        scale = min(width, height)*.78/extent
    positions = project(vertices, basis, center, scale, width, height)
    colors = color_surface(partition, contact, sides=sides)
    # Smooth shading estimated from area-weighted normals, applied equally to all hands.
    tri = vertices[faces]
    normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    vn = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(vn, faces[:, k], normal)
    vn /= np.linalg.norm(vn, axis=-1, keepdims=True).clip(1e-12)
    shade = .70+.30*np.abs(vn @ basis[:, 2])
    colors *= shade[:, None]
    boundary_partition = partition if sides is None else (partition[:, :, None]*sides[:, None, :]).reshape(-1, 54)
    _raster(image, depth, positions, faces.astype(np.int32), colors, _boundaries(boundary_partition, faces))
    if object_data is not None:
        ov, of, field = object_data
        oc = color_surface(None, field=field)
        op = project(ov, basis, center, scale, width, height)
        _raster(image, depth, op, of.astype(np.int32), oc, np.ones((len(of), 3), np.float32))
    if labels:
        for region in range(18):
            weight = partition[:, region]
            if weight.max() < .25:
                continue
            mask = weight > max(.3, weight.max()*.65)
            # Prefer visible, camera-facing surface points. A front-half average
            # includes cylindrical sidewalls and can mislabel a visible pad L.
            xy = np.rint(positions[:, :2]).astype(int)
            inside = ((xy >= 0) & (xy < [width, height])).all(-1)
            visible = np.zeros(len(vertices), bool)
            ids = np.flatnonzero(inside)
            visible[ids] = positions[ids, 2] >= depth[xy[ids, 1], xy[ids, 0]]-.003
            front = np.flatnonzero(mask & visible & (vn @ basis[:, 2] > .25))
            if not len(front):
                continue
            importance = weight[front]*np.clip(vn[front] @ basis[:, 2], 0, 1)**4
            point = np.average(positions[front], axis=0, weights=importance)
            x, y = int(point[0]), int(point[1])
            if not (12 <= x < width-14 and 35 <= y < height-12):
                continue
            cv2.circle(image, (x, y), 10, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(image, (x, y), 10, (40, 40, 40), 1, cv2.LINE_AA)
            label = str(region+1)
            if sides is not None:
                label += "PLD"[np.average(sides[front], axis=0, weights=importance).argmax()]
            text(image, label, (x-8 if region < 9 else x-11, y+4), .30)
    return image


def _load(path):
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def _canonical(joints):
    cal = recipe(joints[0], joints[[5, 9, 13, 17]])
    return np.stack((-cal[:, 1], cal[:, 0], cal[:, 2]), -1)


def legend(width=2000):
    image = np.full((170, width, 3), 249, np.uint8)
    for f, name in enumerate(FINGERS):
        x = 20+f*(width//5)
        text(image, name.upper(), (x, 22), .55)
        for k, role in enumerate(("tip / precision", "middle / envelope", "root / support")):
            region = 3*f+k
            y = 47+k*24
            cv2.rectangle(image, (x, y-12), (x+17, y+3), (COLORS[region]*255).astype(int).tolist(), -1)
            text(image, f"{region+1}: {role}", (x+24, y), .48)
    text(image, "PALM: 16 radial / thumb side     17 central     18 ulnar / little side", (20, 130), .55)
    text(image, "P = palmar / grasp candidate    L = lateral / separate evidence    D = dorsal / excluded from grasp labels", (20, 155), .55)
    return image


def atlas(config, surfaces, output):
    panels = []
    for name, surface in surfaces.items():
        if name == "mano":
            vertices = surface["vertices"]
            basis = _canonical(surface["joints"])
        else:
            vertices = transform(surface["vertices"], surface["neutral_poses"], surface["links"])
            spec = config["hands"][name]
            names = list(surface["link_names"])
            bases = [surface["neutral_poses"][names.index(spec["chains"][f][0]), :3, 3]
                     for f in ("index", "middle", "ring", "little") if f in spec["chains"]]
            wrist = surface["neutral_poses"][names.index(spec["wrist"]), :3, 3]
            cal = recipe(wrist, np.asarray(bases))
            basis = np.stack((-cal[:, 1], cal[:, 0], cal[:, 2]), -1)
        center = (vertices.min(0)+vertices.max(0))/2
        views = []
        for sign, side in ((1, "PALMAR VIEW"), (-1, "DORSAL VIEW")):
            view = basis.copy()
            view[:, [0, 2]] *= sign
            panel = render_panel(vertices, surface["faces"], surface["partition"], view, center,
                                 width=500, height=530, labels=True, sides=surface["side_weights"])
            text(panel, f"{name.upper()} / {side}", (15, 28), .65)
            if name in ("leap", "allegro"):
                text(panel, "IDs 13-15: absent (no little finger)", (15, 510), .48)
            views.append(panel)
        panels.append(np.hstack(views))
    board = np.vstack((*[np.hstack(panels[i:i+2]) for i in range(0, 8, 2)], legend()))
    cv2.imwrite(str(output / "functional_partition_atlas.png"), cv2.cvtColor(board, cv2.COLOR_RGB2BGR))


def _panel_frame(name, surface, track, gt, obj, t, basis, center, mode, width, height, labels, radius):
    vertices = gt["vertices"][t] if name == "mano" else transform(surface["vertices"], track["poses"][t], surface["links"])
    partition = gt["partition"] if name == "mano" else surface["partition"]
    T = gt["object_pose"][t]
    ov = obj["vertices"] @ T[:3, :3].T+T[:3, 3]
    field = track["object_field"][t].astype(np.float32)[obj["vertex_sample"]]
    contact = track["vertex_grasp_contact"][t].astype(np.float32) if mode == "contact" else None
    sides = gt["side_weights"] if name == "mano" else surface["side_weights"]
    panel = render_panel(vertices, surface["faces"], partition, basis, center, width, height,
                         contact=contact, object_data=(ov, obj["faces"], field), labels=labels,
                         scale=min(width, height)*.42/radius, sides=sides)
    text(panel, name.upper(), (12, 25), .7)
    # Object-only, enlarged inset exposes region mapping even when the hand occludes it.
    size = int(width*.30)
    inset = np.full((size, size, 3), 242, np.uint8)
    depth = np.full((size, size), -1e10, np.float32)
    p = project(ov, basis, T[:3, 3], size*5.4, size, size)
    _raster(inset, depth, p, obj["faces"].astype(np.int32), color_surface(None, field=field),
            np.ones((len(obj["faces"]), 3), np.float32))
    if labels:
        _object_ids(inset, p, field, radius=8)
    panel[height-size:height, width-size:width] = inset
    text(panel, "object IDs", (width-size+3, height-size+15), .35)
    return panel


def _object_ids(image, projected, field, radius=10):
    mass = field.sum(0)
    if mass.max() < 1e-6:
        return
    candidates = np.flatnonzero(mass > .12*mass.max())
    candidates = sorted(candidates, key=lambda r: -mass[r])[:6]
    occupied = []
    for region in candidates:
        weights = field[:, region]
        selected = weights > max(weights.max()*.65, .03)
        if not selected.any():
            continue
        point = np.average(projected[selected], weights=weights[selected], axis=0)
        x = int(np.clip(point[0], radius+1, image.shape[1]-radius-1))
        y = int(np.clip(point[1], radius+17, image.shape[0]-radius-1))
        anchor = (x, y)
        for _ in range(12):
            if all(np.hypot(x-a, y-b) > 2*radius+1 for a, b in occupied):
                break
            y = y-2*radius-2 if y > image.shape[0]/2 else y+2*radius+2
            y = int(np.clip(y, radius+17, image.shape[0]-radius-1))
            x = int(np.clip(x+radius, radius+1, image.shape[1]-radius-1))
        occupied.append((x, y))
        color = (COLORS[region]*255).astype(int).tolist()
        if (x, y) != anchor:
            cv2.line(image, anchor, (x, y), color, 1, cv2.LINE_AA)
            cv2.circle(image, anchor, 2, color, -1, cv2.LINE_AA)
        cv2.circle(image, (x, y), radius, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(image, (x, y), radius, color, 2, cv2.LINE_AA)
        text(image, region+1, (x-4 if region < 9 else x-7, y+4), .33)


def object_board(source, gt, tracks, obj, t, basis, output):
    panels = []
    T = gt["object_pose"][t]
    vertices = obj["vertices"] @ T[:3, :3].T+T[:3, 3]
    for name, track in tracks.items():
        field = track["object_field"][t].astype(np.float32)[obj["vertex_sample"]]
        panel = np.full((440, 500, 3), 249, np.uint8)
        text(panel, name.upper()+ (" / GT TARGET" if name == "mano" else " / ACTUAL"), (15, 25), .7)
        for k, sign in enumerate((1, -1)):
            view = basis.copy()
            view[:, [0, 2]] *= sign
            points = project(vertices, view, T[:3, 3], 1500, 250, 365)
            image = np.full((365, 250, 3), 249, np.uint8)
            depth = np.full((365, 250), -1e10, np.float32)
            _raster(image, depth, points, obj["faces"].astype(np.int32), color_surface(None, field=field),
                    np.ones((len(obj["faces"]), 3), np.float32))
            # Number only regions with evidence on the visible half of this view.
            visible = points[:, 2] >= np.median(points[:, 2])
            _object_ids(image, points[visible], field[visible])
            panel[40:405, k*250:(k+1)*250] = image
            text(panel, "FRONT" if k == 0 else "BACK", (k*250+95, 428), .45)
        panels.append(panel)
    heading = np.full((65, 2000, 3), 249, np.uint8)
    text(heading, f"{source} | object contact region IDs | source frame {int(gt['source_frames'][t])}", (20, 26), .7)
    text(heading, "Gaussian soft color; numbered strongest active regions; opposite views expose occluded object surface", (20, 52), .6)
    board = np.vstack((heading, np.hstack(panels[:4]), np.hstack(panels[4:]), legend()))
    key = source.split("/")[-1]
    cv2.imwrite(str(output / f"{key}_object_regions.png"), cv2.cvtColor(board, cv2.COLOR_RGB2BGR))


def render_sequence(config, source, clip, surfaces, obj, output):
    import imageio.v2 as imageio

    key = source.split("/")[-1]
    directory = output / "sequences" / key
    gt = _load(directory / "mano.npz")
    tracks = {name: gt if name == "mano" else _load(directory / f"{name}.npz") for name in surfaces}
    centers, radii = view_bounds(surfaces, tracks, gt, obj)
    t = clip["peak_contact_frame"]
    basis = _canonical(gt["joints"][t])
    # Tilt toward an oblique view so the object and wrapping fingers are both visible.
    from scipy.spatial.transform import Rotation
    basis = basis @ Rotation.from_euler("xy", [12, -20], degrees=True).as_matrix()
    center = centers[t]
    object_board(source, gt, tracks, obj, t, basis, output)
    for mode in ("partitions", "contact"):
        panels = [_panel_frame(n, s, tracks[n], gt, obj, t, basis, center, mode, 500, 460, True, radii[t])
                  for n, s in surfaces.items()]
        heading = np.full((70, 2000, 3), 249, np.uint8)
        text(heading, f"{source}  |  GT peak proximity frame {int(gt['source_frames'][t])}", (20, 25), .75)
        text(heading, f"{mode.upper()} | Gaussian sigma = 8 mm | object insets: MANO target / robot actual | geometric labels", (20, 54), .6)
        board = np.vstack((heading, np.hstack(panels[:4]), np.hstack(panels[4:]), legend()))
        cv2.imwrite(str(output / f"{key}_{mode}.png"), cv2.cvtColor(board, cv2.COLOR_RGB2BGR))
    if clip["last_contact_frame"] is not None:
        last = clip["last_contact_frame"]
        panels = [_panel_frame(n, s, tracks[n], gt, obj, last, basis, centers[last], "contact", 500, 460, True, radii[last])
                  for n, s in surfaces.items()]
        heading = np.full((70, 2000, 3), 249, np.uint8)
        text(heading, f"{source} | last GT geometric-contact frame {int(gt['source_frames'][last])}", (20, 28), .75)
        text(heading, "Last retained frame with mean object Gaussian evidence > 0.02; not a force measurement", (20, 55), .6)
        board = np.vstack((heading, np.hstack(panels[:4]), np.hstack(panels[4:]), legend()))
        cv2.imwrite(str(output / f"{key}_last_contact.png"), cv2.cvtColor(board, cv2.COLOR_RGB2BGR))
    # Native timestamps, every third frame: 30 Hz source shown at 10 Hz.
    indices = np.arange(0, len(gt["vertices"]), 3)
    writer = imageio.get_writer(str(output / f"{key}_contact.mp4"), fps=10, codec="libx264", macro_block_size=2)
    try:
        for frame in indices:
            panels = [_panel_frame(n, s, tracks[n], gt, obj, int(frame), basis, centers[frame], "contact", 400, 360, False, radii[frame])
                      for n, s in surfaces.items()]
            board = np.vstack((np.hstack(panels[:4]), np.hstack(panels[4:])))
            text(board, f"source frame {int(gt['source_frames'][frame])} / {int(gt['source_frames'][-1])}", (270, 24), .55)
            writer.append_data(board)
    finally:
        writer.close()
    write_html(config, key, source, surfaces, tracks, gt, obj, indices, basis, centers, radii, output)
    print(f"Visualized {source}: 8 morphologies, {len(indices)} frames", flush=True)


def _pack(array, dtype):
    array = np.ascontiguousarray(array, dtype=dtype)
    return dict(shape=list(array.shape), dtype=str(array.dtype),
                data=base64.b64encode(gzip.compress(array.tobytes(), mtime=0)).decode())


def view_bounds(surfaces, tracks, gt, obj):
    """Shared display camera only; original world-space trajectories are untouched."""
    centers, radii = [], []
    for t, T in enumerate(gt["object_pose"]):
        points = [obj["vertices"] @ T[:3, :3].T+T[:3, 3], gt["vertices"][t]]
        for name, surface in surfaces.items():
            if name != "mano":
                points.append(transform(surface["vertices"], tracks[name]["poses"][t], surface["links"]))
        points = np.concatenate(points)
        center = (points.min(0)+points.max(0))/2
        centers.append(center)
        radii.append(max(float(np.linalg.norm(points-center, axis=-1).max()), .12))
    return np.asarray(centers), np.asarray(radii)


def write_html(config, key, source, surfaces, tracks, gt, obj, indices, basis, centers, radii, output):
    strength = gt["object_field"].astype(np.float32).max(-1).mean(-1)
    peak = int(strength.argmax())
    active = np.flatnonzero(strength > .02)
    last = int(active[-1]) if len(active) else peak
    indices = np.unique(np.r_[indices, peak, last])
    data = dict(source=source, frames=gt["source_frames"][indices].tolist(), basis=basis.tolist(),
                peak_frame=int(np.flatnonzero(indices == peak)[0]),
                last_frame=int(np.flatnonzero(indices == last)[0]),
                centers=centers[indices].tolist(), radii=radii[indices].tolist(),
                sigma_mm=config["sigma_m"]*1000, hands=[],
                object={k: _pack(obj[k], "float32" if k == "vertices" else "int32")
                        for k in ("vertices", "faces", "vertex_sample")},
                object_poses=_pack(gt["object_pose"][indices], "float32"), colors=COLORS.tolist())
    for name, surface in surfaces.items():
        track = tracks[name]
        hand = dict(name=name, faces=_pack(surface["faces"], "int32"),
                    vertices=_pack(gt["vertices"][indices] if name == "mano" else surface["vertices"], "float32"),
                    partition=_pack(np.round((gt["partition"] if name == "mano" else surface["partition"])*255), "uint8"),
                    contact=_pack(np.round(track["vertex_contact"][indices].astype(np.float32)*255), "uint8"),
                    sides=_pack(np.round((gt["side_weights"] if name == "mano" else surface["side_weights"])*255), "uint8"),
                    object_surface_field=_pack(np.round(track["object_surface_field"][indices].astype(np.float32)*255), "uint8"),
                    object_field=_pack(np.round(track["object_field"][indices].astype(np.float32)*255), "uint8"))
        if name != "mano":
            hand.update(poses=_pack(track["poses"][indices], "float32"), links=_pack(surface["links"], "int32"),
                        support=(np.flatnonzero(surface["support_mask"])+1).tolist())
        else:
            hand["support"] = list(range(1, 19))
        data["hands"].append(hand)
    template = Path(__file__).with_name("functional_viewer.html").read_text()
    (output / f"{key}.html").write_text(template.replace("/*__DATA__*/", json.dumps(data, separators=(",", ":"))))


def render_experiment(config):
    output = Path(config["output"])
    surfaces = {name: _load(output / "surfaces" / f"{name}.npz") for name in ("mano", *config["hands"])}
    if any(str(s.get("schema_version", "")) != CONTACT_SCHEMA for s in surfaces.values()):
        raise ValueError("old functional labels have no palmar/dorsal identity; regenerate v2 data")
    obj = _load(output / "surfaces/object.npz")
    atlas(config, surfaces, output)
    report = json.loads((output / "report.json").read_text())
    for source in config["visualize_sources"]:
        clip = next((c for c in report["clips"] if c["source"] == source), None)
        if clip is not None:
            render_sequence(config, source, clip, surfaces, obj, output)
    write_index(config, report, output)


def write_index(config, report, output):
    cards = []
    clip_count = len(report["clips"])
    frame_count = sum(clip["frames"] for clip in report["clips"])
    for source in config["visualize_sources"]:
        clip = next((c for c in report["clips"] if c["source"] == source), None)
        if clip is None:
            continue
        key = source.split("/")[-1]
        cards.append(f'''<article><h2>{source}</h2>
          <a href="{key}.html"><img src="{key}_contact.png" alt="MANO 与七种灵巧手的接触分区"></a>
          <p><a href="{key}.html">交互查看 / 逐帧 / 旋转</a>
          <a href="{key}_contact.mp4">播放视频</a>
          <a href="{key}_partitions.png">分区边界与编号</a>
          <a href="{key}_object_regions.png">物体正反面对应</a>
          <a href="{key}_last_contact.png">末次接近帧</a></p></article>''')
    rows = []
    for name, result in report["aggregate"].items():
        if "test" in result:
            test = result["test"]
            rows.append(f"<tr><td>{name.upper()}</td><td>{test['supported_micro_iou']:.3f}</td>"
                        f"<td>{test['tip_error_mm']:.2f}</td>"
                        f"<td>{test['unsupported_gt_mass_fraction']:.1%}</td></tr>")
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
      <meta name="viewport" content="width=device-width,initial-scale=1"><title>功能接触分区实验</title>
      <style>body{{font:15px system-ui,sans-serif;color:#253046;background:#f5f7fa;max-width:1350px;margin:28px auto;padding:0 20px}}
      h1{{font-size:27px}}h2{{font-size:17px}}article,section{{background:white;padding:20px;margin:20px 0;border:1px solid #dce2eb;border-radius:10px}}
      img{{width:100%;max-width:1100px;display:block;margin:auto}}a{{color:#1f60aa;margin-right:16px;line-height:2}}
      table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #e2e7ee;padding:9px;text-align:left}}small{{color:#56647b}}</style>
      <h1>MANO → 多形态灵巧手：功能接触分区</h1>
      <p>{clip_count} 条序列 · {frame_count:,} 个有效 GT 帧 · MANO + 七种手 · 18 部位 × 掌侧/侧面/背侧 · 高斯宽度 8 mm</p>
      <p>掌侧保留功能色，侧面为琥珀混色，背侧为暗灰混色；编号 P/L/D 明确侧别。抓握标签只取掌侧。交互页面可逐区检查手与物体的对应，
      并切换 MANO 目标与重定向后的实际接触。</p>
      <section><h2>统一分区图谱</h2><a href="functional_partition_atlas.png"><img src="functional_partition_atlas.png" alt="18 区功能图谱"></a></section>
      {''.join(cards)}
      <section><h2>GT 对照结果：测试集</h2><table><tr><th>手</th><th>支持区域软 IoU</th><th>指尖误差 / mm</th><th>缺失 GT 标签质量</th></tr>
      {''.join(rows)}</table><p>LEAP、Allegro 没有小指，13–15 区保留为空。功能编号定义一致，实际接触仍存在偏差。</p>
      <small>当前是一个物体上的几何分析；接近软标签不能证明接触力、力闭合或物理稳定性。
      “末次接近帧”只指保留有效段中的几何阈值帧。Aero 仅验证运动学。</small></section></html>'''
    (output / "index.html").write_text(page)
