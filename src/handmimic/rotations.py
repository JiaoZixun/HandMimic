"""Differentiable rotations. Public tensors use quaternion wxyz, SI units."""

import torch
import torch.nn.functional as F


def normalize(q):
    return F.normalize(q, dim=-1, eps=1e-8)


def conj(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def mul(a, b):
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return torch.cat(
        (aw * bw - (av * bv).sum(-1, keepdim=True), aw * bv + bw * av + torch.linalg.cross(av, bv)),
        -1,
    )


def apply(q, v):
    q = normalize(q)
    u = q[..., 1:]
    uv = torch.linalg.cross(u, v)
    return v + 2 * (q[..., :1] * uv + torch.linalg.cross(u, uv))


def exp(v):
    a = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    return torch.cat((torch.cos(a / 2), 0.5 * torch.sinc(a / (2 * torch.pi)) * v), -1)


def log(q):
    q = normalize(q)
    q = torch.where(q[..., :1] < 0, -q, q)
    a = torch.linalg.vector_norm(q[..., 1:], dim=-1, keepdim=True)
    scale = 2 * torch.atan2(a, q[..., :1].clamp_min(1e-8)) / a.clamp_min(1e-8)
    return q[..., 1:] * torch.where(a < 1e-5, 2 + a * a / 3, scale)


def matrix(q):
    q = normalize(q)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(*q.shape[:-1], 3, 3)


def rot6d(q):
    return matrix(q)[..., :, :2].reshape(*q.shape[:-1], 6)
