"""Fused wrist PD, matching the native finite-wrench controller."""

import warp as wp


@wp.kernel
def wrist_pd(qpos: wp.array2d(dtype=wp.float32), qvel: wp.array2d(dtype=wp.float32),
             target: wp.array2d(dtype=wp.float32), wrench: wp.array3d(dtype=wp.float32),
             root: int):
    w = wp.tid()
    av = wp.vec3(qpos[w, 4], qpos[w, 5], qpos[w, 6])
    bv = wp.vec3(target[w, 4], target[w, 5], target[w, 6])
    aw, bw = qpos[w, 3], target[w, 3]
    ev = aw * bv - bw * av - wp.cross(av, bv)
    ew = aw * bw + wp.dot(av, bv)
    norm = wp.sqrt(ew * ew + wp.dot(ev, ev))
    ev = ev / wp.max(norm, 1.0e-8)
    ew = ew / wp.max(norm, 1.0e-8)
    if ew < 0.0:
        ew = -ew
        ev = -ev
    angle = wp.length(ev)
    scale = 2.0 + angle * angle / 3.0
    if angle >= 1.0e-5:
        scale = 2.0 * wp.atan2(angle, wp.max(ew, 1.0e-8)) / angle
    error = ev * scale
    torque = wp.vec3(0.0)
    for j in range(3):
        wrench[w, root, j] = wp.clamp(400.0 * (target[w, j] - qpos[w, j]) - 40.0 * qvel[w, j], -60.0, 60.0)
        torque[j] = wp.clamp(20.0 * error[j] - qvel[w, j + 3], -4.0, 4.0)
    qnorm = wp.sqrt(aw * aw + wp.dot(av, av))
    av = av / wp.max(qnorm, 1.0e-8)
    normalized_aw = aw / wp.max(qnorm, 1.0e-8)
    uv = wp.cross(av, torque)
    world = torque + 2.0 * (normalized_aw * uv + wp.cross(av, uv))
    for j in range(3):
        wrench[w, root, j + 3] = world[j]
