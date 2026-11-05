"""Metric object surface descriptors and exact bounded-memory proximity queries."""

import numpy as np
import trimesh


def surface_descriptor(mesh, count=64, seed=0):
    points, _ = trimesh.sample.sample_surface(mesh, count, seed=seed)
    # Preserve scale and object-frame origin: both affect contact dynamics.
    return points.astype(np.float32)


def closest_surface(mesh, points):
    try:
        nearest, dist, _ = trimesh.proximity.closest_point(mesh, points)
    except ModuleNotFoundError as e:
        if e.name != "rtree":
            raise
        chunks = np.array_split(points, max(1, int(np.ceil(len(points) / 16))))
        results = [trimesh.proximity.closest_point_naive(mesh, chunk) for chunk in chunks]
        nearest = np.concatenate([x[0] for x in results])
        dist = np.concatenate([x[1] for x in results])
    return nearest, dist
