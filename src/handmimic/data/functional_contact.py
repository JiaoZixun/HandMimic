"""Shared MANO/robot surface semantics and bidirectional Gaussian contact labels.

These are geometric soft labels, not measured force, friction, or grasp success.
Region identity is fixed in the neutral surface, never chosen to hide GT errors.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

CONTACT_SCHEMA = "functional_surface_v2"
SIDES = ("palmar", "lateral", "dorsal")


class SurfaceDistanceGrid:
    """Fast unsigned distance to dense surface samples, with a measured grid error.

    Samples are rounded to a 1 mm lattice; EDT and trilinear lookup avoid costly
    repeated nearest-neighbor queries inside hollow object surface point clouds.
    The padded domain includes all points with nonzero truncated Gaussian label.
    """

    def __init__(self, samples, padding, resolution=0.001):
        from scipy.ndimage import distance_transform_edt
        self.resolution = resolution
        self.origin = np.floor((np.min(samples, axis=0)-padding-resolution)/resolution)*resolution
        shape = np.ceil((np.max(samples, axis=0)+padding+resolution-self.origin)/resolution).astype(int)+1
        grid = np.ones(shape, bool)
        indices = np.rint((samples-self.origin)/resolution).astype(int)
        grid[tuple(indices.T)] = False
        distance, self.nearest = distance_transform_edt(grid, return_indices=True)
        self.grid = (distance*resolution).astype(np.float32)

    def query(self, points):
        from scipy.ndimage import map_coordinates
        coordinates = (points-self.origin)/self.resolution
        inside = ((coordinates >= 0) & (coordinates <= np.asarray(self.grid.shape)-1)).all(-1)
        distance = np.full(len(points), np.inf, np.float32)
        distance[inside] = map_coordinates(self.grid, coordinates[inside].T, order=1, prefilter=False)
        nearest = np.full_like(points, np.nan, dtype=np.float32)
        indices = np.rint(coordinates[inside]).astype(int)
        nearest[inside] = self.nearest[:, indices[:, 0], indices[:, 1], indices[:, 2]].T * self.resolution + self.origin
        return distance, nearest

FINGERS = ("thumb", "index", "middle", "ring", "little")
REGION_COUNT = 18
COLORS = np.array([
    [227, 74, 51], [247, 126, 77], [253, 187, 132],
    [27, 158, 119], [70, 190, 153], [143, 218, 183],
    [40, 110, 210], [83, 157, 227], [152, 197, 239],
    [131, 71, 187], [171, 117, 209], [204, 173, 227],
    [203, 97, 10], [234, 151, 46], [250, 199, 111],
    [208, 55, 128], [111, 112, 119], [25, 171, 187],
], dtype=np.float32) / 255


def taxonomy():
    result = []
    roles = (("distal", "precision_contact"), ("middle", "enveloping_contact"),
             ("proximal", "root_support"))
    for f, finger in enumerate(FINGERS):
        for k, (segment, function) in enumerate(roles):
            result.append(dict(id=3 * f + k + 1, name=f"{finger}_{segment}",
                               function=function, color=(COLORS[3*f+k]*255).astype(int).tolist()))
    for k, (name, function) in enumerate((
        ("palm_radial", "thumb_side_support"), ("palm_central", "central_support"),
        ("palm_ulnar", "little_side_support"),
    )):
        result.append(dict(id=16+k, name=name, function=function,
                           color=(COLORS[15+k]*255).astype(int).tolist()))
    return result


def surface_taxonomy():
    """Flattening order is region-major: (region - 1) * 3 + side."""
    return [dict(id=3*(r["id"]-1)+s+1, region_id=r["id"], side=side,
                 name=f"{r['name']}_{side}", grasp_eligible=(s == 0))
            for r in taxonomy() for s, side in enumerate(SIDES)]


def vertex_normals(vertices, faces):
    triangles = vertices[faces]
    normals = np.zeros_like(vertices)
    area_normal = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    for k in range(3):
        np.add.at(normals, faces[:, k], area_normal)
    return normals / np.linalg.norm(normals, axis=-1, keepdims=True).clip(1e-12)


def surface_sides(points, normals, wrist, bases, chains, partition):
    """Fixed anatomical sides in a right hand's neutral material surface.

    Project the palm-facing axis perpendicular to each local bone segment.
    This follows curved fingers and is independent of the camera/object pose.
    Side bands deliberately have zero palmar membership on back-facing normals.
    """
    forward = np.mean(bases, axis=0)-wrist
    radial = bases[0]-bases[-1]
    palmar = np.cross(forward, radial)
    length = np.linalg.norm(palmar)
    if length < 1e-10:
        raise ValueError("degenerate right-hand palm frame")
    palmar /= length
    direction = partition[:, 15:].sum(-1, keepdims=True)*palmar
    for f, chain in enumerate(chains):
        if chain is None:
            continue
        a, delta = chain[:-1], np.diff(chain, axis=0)
        length2 = np.square(delta).sum(-1).clip(1e-12)
        alpha = np.clip(np.einsum("psd,sd->ps", points[:, None]-a, delta)/length2, 0, 1)
        near = a[None]+alpha[..., None]*delta
        segment = np.square(points[:, None]-near).sum(-1).argmin(-1)
        tangent = delta[segment]/np.sqrt(length2[segment, None])
        pad = palmar-np.sum(tangent*palmar, axis=-1, keepdims=True)*tangent
        pad /= np.linalg.norm(pad, axis=-1, keepdims=True).clip(1e-12)
        direction += partition[:, 3*f:3*f+3].sum(-1, keepdims=True)*pad
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True).clip(1e-12)
    score = np.sum(normals*direction, axis=-1)
    palmar_weight = np.clip((score-.25)/.5, 0, 1)
    dorsal_weight = np.clip((-score-.25)/.5, 0, 1)
    return np.stack((palmar_weight, 1-palmar_weight-dorsal_weight, dorsal_weight), -1).astype(np.float32)


def surface_partition(partition, sides):
    return (partition[..., :, None]*sides[..., None, :]).reshape(*partition.shape[:-1], 54)


def facing_weight(points, normals, targets, tolerance=1e-6):
    """Reject evidence through the back of a surface, including thin fingers."""
    delta = targets-points
    distance = np.linalg.norm(delta, axis=-1)
    cosine = np.sum(delta*normals, axis=-1)/distance.clip(1e-12)
    return np.nan_to_num(np.where(distance <= tolerance, 1, np.clip(cosine/.25, 0, 1))).astype(np.float32)


def arclength_coordinate(points, chain):
    """Closest point along a digit skeleton; normalized root=0, tip=1."""
    a, b = np.asarray(chain[:-1]), np.asarray(chain[1:])
    delta = b - a
    length = np.linalg.norm(delta, axis=1)
    if length.sum() < 1e-5:
        raise ValueError("degenerate finger chain")
    alpha = np.clip(np.einsum("psd,sd->ps", points[:, None] - a, delta)
                    / np.maximum(length**2, 1e-12), 0, 1)
    nearest = a[None] + alpha[..., None] * delta[None]
    segment = np.square(points[:, None] - nearest).sum(-1).argmin(-1)
    cumulative = np.r_[0, np.cumsum(length)]
    return (cumulative[segment] + alpha[np.arange(len(points)), segment] * length[segment]) / length.sum()


def finger_partition(points, chain):
    u = arclength_coordinate(np.asarray(points), np.asarray(chain))
    # IDs are distal, middle, proximal; all hands use the same normalized landmarks.
    logits = -0.5 * ((u[:, None] - np.array([5/6, 0.5, 1/6])) / 0.14)**2
    weights = np.exp(logits - logits.max(-1, keepdims=True))
    return weights / weights.sum(-1, keepdims=True)


def palm_partition(points, wrist, bases):
    """Three common support zones anchored to radial/central/ulnar MCP geometry."""
    radial, ulnar = bases[0], bases[-1]
    # The palm center must not jump to a different digit when one is absent.
    central = 0.5*(radial+ulnar)
    anchors = np.stack([0.4*wrist + 0.6*radial, 0.4*wrist + 0.6*central,
                        0.4*wrist + 0.6*ulnar])
    width = max(np.linalg.norm(radial - ulnar), 0.035)
    logits = -0.5 * np.square(points[:, None] - anchors).sum(-1) / (0.24*width)**2
    weight = np.exp(logits - logits.max(-1, keepdims=True))
    return weight / weight.sum(-1, keepdims=True)


def mano_partition(vertices, joints, skin_weights):
    result = np.zeros((len(vertices), REGION_COUNT), np.float32)
    skin_groups = ([13, 14, 15], [1, 2, 3], [4, 5, 6], [10, 11, 12], [7, 8, 9])
    for finger, group in enumerate(skin_groups):
        mass = skin_weights[:, group].sum(-1)
        chain = joints[np.arange(1 + 4*finger, 5 + 4*finger)]
        result[:, 3*finger:3*finger+3] = mass[:, None] * finger_partition(vertices, chain)
    result[:, 15:] = skin_weights[:, :1] * palm_partition(
        vertices, joints[0], joints[[5, 9, 13, 17]])
    result /= result.sum(-1, keepdims=True).clip(1e-12)
    return result


def gaussian(distance, sigma):
    """Unit peak at the surface, sigma in metres, truncate beyond 3 sigma."""
    distance = np.asarray(distance)
    return np.where(distance <= 3*sigma, np.exp(-0.5*(distance/sigma)**2), 0).astype(np.float32)


def object_contact_field(object_points, hand_points, partition, sigma, neighbors=32,
                         hand_normals=None, object_normals=None):
    """Independent region channels, max of Gaussian surface evidence per channel.

    Queries use nearby area-sampled hand surface points; the surface sampling and
    neighbor count are recorded. Channels are NOT forced to sum to one: opposing
    digits may both legitimately cover one object neighborhood.
    """
    distance, indices = cKDTree(hand_points).query(object_points, k=min(neighbors, len(hand_points)))
    if distance.ndim == 1:
        distance, indices = distance[:, None], indices[:, None]
    evidence = gaussian(distance, sigma)
    if hand_normals is not None:
        evidence *= facing_weight(hand_points[indices], hand_normals[indices], object_points[:, None])
    if object_normals is not None:
        evidence *= facing_weight(
            object_points[:, None], object_normals[:, None], hand_points[indices]
        )
        if hand_normals is not None:
            opposing = -(hand_normals[indices] * object_normals[:, None]).sum(-1)
            evidence *= np.clip((opposing - .25) / .5, 0, 1)
    field = (evidence[..., None] * partition[indices]).max(1)
    return field.astype(np.float32)


def conditional_regions(field):
    mass = field.sum(-1, keepdims=True)
    return np.divide(field, mass, out=np.zeros_like(field), where=mass > 1e-6)


def soft_iou(target, actual, axis=None):
    return np.minimum(target, actual).sum(axis=axis) / np.maximum(target, actual).sum(axis=axis).clip(1e-12)


def surface_samples(mesh, partition, count, seed):
    """Area sampling preserves barycentric soft memberships and sampling density."""
    import trimesh
    points, face_ids = trimesh.sample.sample_surface(mesh, count, seed=seed)
    bary = trimesh.triangles.points_to_barycentric(mesh.triangles[face_ids], points)
    weights = np.einsum("ni,nij->nj", bary, partition[mesh.faces[face_ids]])
    return points.astype(np.float32), weights.astype(np.float32), face_ids, bary


def simplify_surface(mesh, voxel):
    """Deterministic vertex clustering for display only; contact samples use full mesh."""
    import trimesh
    vertices = np.asarray(mesh.vertices)
    _, inverse = np.unique(np.floor(vertices / voxel).astype(np.int32), axis=0, return_inverse=True)
    count = np.bincount(inverse)
    reduced = np.stack([np.bincount(inverse, weights=vertices[:, k]) / count for k in range(3)], -1)
    faces = inverse[np.asarray(mesh.faces)]
    valid = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = np.unique(faces[valid], axis=0)
    return trimesh.Trimesh(reduced, faces, process=False)
