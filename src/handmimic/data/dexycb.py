"""Read master-camera HOI labels and move them into a measured Z-up table frame."""

from pathlib import Path
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

YCB = (
    "002_master_chef_can",
    "003_cracker_box",
    "004_sugar_box",
    "005_tomato_soup_can",
    "006_mustard_bottle",
    "007_tuna_fish_can",
    "008_pudding_box",
    "009_gelatin_box",
    "010_potted_meat_can",
    "011_banana",
    "019_pitcher_base",
    "021_bleach_cleanser",
    "024_bowl",
    "025_mug",
    "035_power_drill",
    "036_wood_block",
    "037_scissors",
    "040_large_marker",
    "051_large_clamp",
    "052_extra_large_clamp",
    "061_foam_brick",
)


def sequences(root, split="train", object_id=None):
    """Official s0 subject/sequence split. Right-hand sequences only for this robot."""
    for subject_i, subject in enumerate(sorted(Path(root).glob("*subject*"))):
        for seq_i, p in enumerate(sorted(subject.iterdir())):
            if not (p / "meta.yml").exists():
                continue
            subset = "train" if seq_i % 5 != 4 else ("val" if subject_i < 2 else "test")
            m = yaml.safe_load((p / "meta.yml").read_text())
            oid = m["ycb_ids"][m["ycb_grasp_ind"]]
            if (
                (split == "all" or subset == split)
                and m["mano_sides"] == ["right"]
                and (object_id is None or oid == object_id)
            ):
                yield p.relative_to(root).as_posix()


def _table_frame(root, seq, meta, ext):
    T = np.eye(4)
    T[:3] = np.asarray(ext["extrinsics"]["apriltag"]).reshape(3, 4)
    tag_cam = np.linalg.inv(T)
    # Robust least-squares background plane around the calibrated AprilTag plane.
    import cv2

    serial = ext["master"]
    depth = cv2.imread(str(seq / serial / "aligned_depth_to_color_000000.png"), -1)
    with np.load(seq / serial / "labels_000000.npz") as d:
        seg = d["seg"]
    if depth is None:
        raise FileNotFoundError(f"missing depth for table calibration: {seq / serial}")
    intr = yaml.full_load(
        (root / "calibration" / "intrinsics" / f"{serial}_640x480.yml").read_text()
    )["color"]
    ys, xs = np.nonzero((seg == 0) & (depth > 0))
    z = depth[ys, xs].astype(float) / 1000
    pts = np.stack(
        ((xs - intr["ppx"]) * z / intr["fx"], (ys - intr["ppy"]) * z / intr["fy"], z), -1
    )
    pts = pts @ tag_cam[:3, :3].T + tag_cam[:3, 3]
    p = pts[
        (np.abs(pts[:, 2]) < 0.03)
        & (pts[:, 0] > 0)
        & (pts[:, 0] < 1.2)
        & (pts[:, 1] > -0.1)
        & (pts[:, 1] < 0.7)
    ]
    if len(p) < 100:
        raise ValueError(f"insufficient table points: {len(p)}")
    for _ in range(5):
        a, b, c = np.linalg.lstsq(np.c_[p[:, :2], np.ones(len(p))], p[:, 2], rcond=None)[0]
        res = p[:, 2] - (a * p[:, 0] + b * p[:, 1] + c)
        p = p[np.abs(res) < max(3 * res.std(), 0.001)]
    normal = np.array([-a, -b, 1.0])
    normal /= np.linalg.norm(normal)
    v = np.cross(normal, [0, 0, 1.0])
    angle = np.arctan2(np.linalg.norm(v), normal[2])
    R = Rotation.from_rotvec(v / max(np.linalg.norm(v), 1e-12) * angle).as_matrix()
    level = np.eye(4)
    level[:3, :3] = R
    level[:3, 3] = -R @ np.array([0, 0, c])
    return level @ tag_cam, dict(
        points=len(p), rms=float(res.std()), tilt_deg=float(np.degrees(angle))
    )


def load(root, name):
    root = Path(root)
    seq = root / name
    meta = yaml.safe_load((seq / "meta.yml").read_text())
    if meta["mano_sides"] != ["right"]:
        raise ValueError(
            "Inspire right prototype uses right-hand clips; left hands require mirrored object meshes"
        )
    ext = yaml.full_load(
        (root / "calibration" / f"extrinsics_{meta['extrinsics']}" / "extrinsics.yml").read_text()
    )
    world, table_stats = _table_frame(root, seq, meta, ext)
    J = []
    for i in range(meta["num_frames"]):
        with np.load(seq / ext["master"] / f"labels_{i:06d}.npz") as d:
            J.append(d["joint_3d"][0])
    J = np.asarray(J)
    valid = np.isfinite(J).all((1, 2)) & (J != -1).all((1, 2))
    with np.load(seq / "pose.npz") as d:
        pose = d["pose_y"][:, meta["ycb_grasp_ind"]]
    valid &= np.isfinite(pose).all(-1) & (np.linalg.norm(pose[:, :4], axis=-1) > 0.9)
    valid &= np.linalg.norm(pose[:, 4:], axis=-1) > 0.01
    # Keep the longest observed interval. Never interpolate across invalid labels.
    edges = np.diff(np.r_[False, valid, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    if not len(starts):
        raise ValueError("no valid hand-object interval")
    k = np.argmax(ends - starts)
    lo, hi = starts[k], ends[k]
    if hi - lo < 10:
        raise ValueError("valid interval shorter than 10 source frames")
    J = J[lo:hi] @ world[:3, :3].T + world[:3, 3]
    pose = pose[lo:hi]
    obj = np.tile(np.eye(4), (len(pose), 1, 1))
    obj[:, :3, :3] = world[:3, :3] @ Rotation.from_quat(pose[:, :4]).as_matrix()
    obj[:, :3, 3] = pose[:, 4:] @ world[:3, :3].T + world[:3, 3]
    # Center XY once for numerical conditioning; no per-frame re-anchoring.
    center = np.r_[obj[0, :2, 3], 0.0]
    J -= center
    obj[:, :3, 3] -= center
    return dict(
        joints=J,
        obj=obj,
        object_id=meta["ycb_ids"][meta["ycb_grasp_ind"]],
        source_start=int(lo),
        table_stats=table_stats,
        world_T_camera=world,
    )


def load_object_trajectory(root, name):
    """Load only calibrated object poses; this path has no MANO/retargeting dependency."""
    root = Path(root)
    seq = root / name
    meta = yaml.safe_load((seq / "meta.yml").read_text())
    oid = int(meta["ycb_ids"][meta["ycb_grasp_ind"]])
    ext = yaml.full_load(
        (root / "calibration" / f"extrinsics_{meta['extrinsics']}" / "extrinsics.yml").read_text()
    )
    world, table_stats = _table_frame(root, seq, meta, ext)
    with np.load(seq / "pose.npz") as source:
        pose = np.asarray(source["pose_y"][:, meta["ycb_grasp_ind"]], dtype=np.float64)
    valid = np.isfinite(pose).all(-1) & (np.linalg.norm(pose[:, :4], axis=-1) > 0.9)
    valid &= np.linalg.norm(pose[:, 4:], axis=-1) > 0.01
    edges = np.diff(np.r_[False, valid, False].astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    if not len(starts):
        raise ValueError("no valid object-pose interval")
    index = int(np.argmax(ends - starts))
    lo, hi = int(starts[index]), int(ends[index])
    if hi - lo < 30:
        raise ValueError("valid object interval shorter than one second")
    pose = pose[lo:hi]
    transforms = np.tile(np.eye(4), (len(pose), 1, 1))
    transforms[:, :3, :3] = world[:3, :3] @ Rotation.from_quat(pose[:, :4]).as_matrix()
    transforms[:, :3, 3] = pose[:, 4:] @ world[:3, :3].T + world[:3, 3]
    center = np.r_[transforms[0, :2, 3], 0.0]
    transforms[:, :3, 3] -= center
    return dict(
        object_id=oid,
        source_start=lo,
        source_frame=np.arange(lo, hi, dtype=np.int32),
        source_time=np.arange(lo, hi, dtype=np.float64) / 30.0,
        raw_T_obj=transforms,
        world_T_camera=world,
        table_stats=table_stats,
        source=name,
    )
