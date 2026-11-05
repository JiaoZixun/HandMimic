"""CPU MANO linear blend skinning from externally supplied model parameters.

This decoder does not import Chumpy, manopth or the DexYCB toolkit. The pickle
loader is only for locally trusted official MANO files, never arbitrary uploads.
"""

import pickle
import numpy as np
from scipy.spatial.transform import Rotation


class _ArrayHolder:
    def __setstate__(self, state):
        self.__dict__.update(state)


class _ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return type(name, (_ArrayHolder,), {})
        return super().find_class(module, name)


def _array(value):
    if hasattr(value, "x"):
        return np.asarray(value.x)
    if hasattr(value, "a") and hasattr(value, "idxs"):
        return _array(value.a).reshape(-1)[value.idxs].reshape(value.preferred_shape)
    return np.asarray(value)


def decode(model_path, side, pose, translation, betas):
    with open(model_path, "rb") as f:
        d = _ModelUnpickler(f, encoding="latin1").load()
    v0 = _array(d["v_template"]) + np.einsum("vck,k->vc", _array(d["shapedirs"]), betas)
    jr = d["J_regressor"] @ v0
    aa = np.concatenate(
        (pose[:, :3], pose[:, 3:48] @ _array(d["hands_components"]) + _array(d["hands_mean"])), -1
    )
    rotations = Rotation.from_rotvec(aa.reshape(-1, 3)).as_matrix().reshape(-1, 16, 3, 3)
    pose_offset = (rotations[:, 1:] - np.eye(3)).reshape(len(pose), 135)
    vp = v0 + np.einsum("vck,bk->bvc", _array(d["posedirs"]), pose_offset)
    parents = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]
    global_t = np.broadcast_to(np.eye(4), (len(pose), 16, 4, 4)).copy()
    for j, p in enumerate(parents):
        local = np.broadcast_to(np.eye(4), (len(pose), 4, 4)).copy()
        local[:, :3, :3] = rotations[:, j]
        local[:, :3, 3] = jr[j] - (jr[p] if p >= 0 else 0)
        global_t[:, j] = local if p < 0 else global_t[:, p] @ local
    skin_t = global_t.copy()
    skin_t[:, :, :3, 3] -= np.einsum("bjrc,jc->bjr", global_t[:, :, :3, :3], jr)
    blended = np.einsum("vj,bjrc->bvrc", _array(d["weights"]), skin_t)
    verts = np.einsum("bvrc,bvc->bvr", blended[:, :, :3, :3], vp) + blended[:, :, :3, 3]
    tip_ids = [745, 317, 444 if side == "right" else 445, 556, 673]
    joints = np.concatenate((global_t[:, :, :3, 3], verts[:, tip_ids]), 1)
    order = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
    return (verts + translation[:, None]).astype(np.float32), (
        joints[:, order] + translation[:, None]
    ).astype(np.float32)
