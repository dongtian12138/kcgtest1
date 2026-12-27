"""Global-camera localization of the plug on the tray. Nominal world and optical units are mm."""

from dataclasses import dataclass
from types import SimpleNamespace

import cv2
import numpy as np

from .arm import G, K
from .rays import Mesh
from .sensor import blocks, disturb

cv2.setNumThreads(1)


@dataclass(frozen=True)
class Tray:
    center: tuple = (520.0, -210.0, 200.0)
    extent: float = 68.0
    limit: float = 28.0
    collar: float = 22.2

    def project(self, K, world, shape):
        # Project the fixture, not the unknown object. K uses pixel corners.
        valid_rigid(world)
        K = np.asarray(K, float)
        if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
            raise ValueError("intrinsics")
        pts = (
            np.array(
                np.meshgrid([-self.extent, self.extent], [-self.extent, self.extent], [-3.0, 47.0])
            )
            .reshape(3, -1)
            .T
        )
        v = (pts + self.center - world[:3, 3]) @ world[:3, :3] @ K.T
        if v[:, 2].min() <= 1:
            raise ValueError("invisible tray")
        xy = v[:, :2] / v[:, 2, None]
        x, y = np.maximum(0, np.floor(xy.min(axis=0)).astype(int))
        a, b = np.minimum(shape[::-1], np.ceil(xy.max(axis=0)).astype(int))
        if x >= a or y >= b:
            raise ValueError("tray outside image")
        return x, y, a, b


def valid_rigid(H):
    if (
        H.shape != (4, 4)
        or not np.isfinite(H).all()
        or not np.allclose(H[-1], [0.0, 0.0, 0.0, 1.0], atol=1e-10, rtol=0.0)
    ):
        raise ValueError("calibration")
    R = H[:3, :3]
    if np.linalg.det(R) < 0 or np.max(abs(R.T @ R - np.eye(3))) > 1e-7:
        raise ValueError("rotation")


def rays(roi, K, world):
    x, y, a, b = roi
    v, u = np.mgrid[y:b, x:a]
    return np.dstack([u + 0.5, v + 0.5, np.ones_like(v)]) @ np.linalg.inv(K).T @ world[:3, :3].T


def dist(p, c):
    return np.hypot(p[..., 0] - c[..., 0], p[..., 1] - c[..., 1])


def hypotheses(points, eye, radius):
    # A pair of observed points gives two possible circle centers.
    # Prefer the side farther from the camera. Reject short chords.
    a, b = points[np.random.default_rng(56129).integers(0, len(points), (2, 128))]
    d = a - b
    n = np.hypot(d[:, 0], d[:, 1])
    sel = (n > radius * 0.8) & (n < radius * 1.96)
    d = d[sel]
    n = n[sel]
    mid = (a[sel] + b[sel]) * 0.5
    u = d[:, ::-1] * [-1.0, 1.0]
    sign = np.where(np.sum(u * (mid - eye), axis=1) > 0.0, 1.0, -1.0)
    return mid + u * (sign * np.sqrt((radius / n) ** 2 - 0.25))[:, None]


def fit(p, eye, radius):
    if len(p) < 60 or len(p) > 2000:
        return None
    c = hypotheses(p, eye, radius)
    if len(c) < 3:
        return None
    err = np.abs(dist(p, c[:, None]) - radius)
    h = c[np.argmin(np.minimum(err, 0.55).sum(axis=1))]
    for _ in range(4):
        n = dist(p, h)
        J = (p - h) / np.maximum(n[:, None], 0.1)
        residual = n - radius
        w = 1.0 / (1.0 + (residual / 0.28) ** 2)
        M = (J * w[:, None]).T
        h = h + np.linalg.solve(M @ J + 1.0e-5 * np.eye(2), M @ residual)
    return h


def coverage(points, c, r0, r1):
    r = dist(points, c)
    support = points[(r > r0) & (r < r1)] - c
    u = np.arctan2(support[:, 1], support[:, 0])
    bins = np.histogram(u, bins=24, range=(-np.pi, np.pi))[0]
    return int(len(support)), int((bins >= 3).sum()), len(support) / max(1, len(points))


def estimate(xyz, eye, tray=Tray()):
    # The top face and any wire rising from it do not enter the center fit.
    origin = np.asarray(tray.center)
    t = xyz - origin
    p = t[
        (np.maximum(abs(t[..., 0]), abs(t[..., 1])) < tray.extent)
        & (t[..., 2] > -2.0)
        & (t[..., 2] < 40.0)
    ]
    support = p[np.abs(p[:, 2]) < 1.7, 2]
    if len(support) < 600:
        return dict(status="SUPPORT")
    plane = np.median(support)
    rough = np.median(abs(support - plane))
    if abs(plane) > 0.75 or rough > 0.5:
        return dict(status="DATUM", offset=plane, roughness=rough)
    z = p[:, 2] - plane

    def band(a, b):
        return p[(z >= a) & (z <= b), :2]

    ring = band(2.9, 4.8)
    center = fit(ring, eye[:2] - origin[:2], tray.collar)
    if center is None:
        return dict(status="LOWER_ARC", samples=len(ring))
    a = coverage(ring, center, tray.collar - 0.5, tray.collar + 0.5)
    b = coverage(band(9.0, 18.0), center, 21.8, 24.2)
    c = coverage(band(23.0, 26.8), center, 17.5, 19.2)
    report = dict(
        offset=plane,
        roughness=rough,
        counts=[q[0] for q in (a, b, c)],
        sectors=[q[1] for q in (a, b, c)],
        fractions=[q[2] for q in (a, b, c)],
    )
    if np.any(np.abs(center) > tray.limit):
        return dict(status="OUTSIDE", **report)
    if a[0] < 55 or a[1] < 6 or a[2] < 0.60:
        return dict(status="RING", **report)
    if min(b[0], c[0]) < 80 or min(b[1], c[1]) < 6 or min(b[2], c[2]) < 0.55:
        return dict(status="PROFILE", **report)
    return dict(status="CENTER_ONLY", position=[*(origin[:2] + center), origin[2] + plane], **report)


def bundle(az, radius=5.0, lead=30.0, bend=80.0, neck=0.0):
    # Body-local coordinates (mm). A curved exit with a round section.
    v = np.arange(0.0, 251.0)
    yaw = np.radians(az)
    s = lead + bend * np.pi / 2
    radial = np.array([np.cos(yaw), np.sin(yaw), 0])
    normal = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    theta = np.clip((v - lead) / bend, 0.0, np.pi / 2)
    axis = (
        radial * (bend * (1.0 - np.cos(theta)) + np.maximum(v - s, 0.0))[:, None]
        + z * (31.0134 + np.minimum(v, lead) + bend * np.sin(theta))[:, None]
    )
    lat = np.cos(theta)[:, None] * radial - np.sin(theta)[:, None] * z
    n = 36
    t = 2.0 * np.pi * np.arange(n) / n
    r = radius + neck * np.clip((16 - v) / 5, 0.0, 1.0)
    p = axis[:, None, :] + r[:, None, None] * (
        np.cos(t)[None, :, None] * lat[:, None, :] + np.sin(t)[None, :, None] * normal
    )
    b = np.arange((len(v) - 1) * n)
    c = b + 1 - n * (b % n == n - 1)
    g = np.vstack([np.stack([b, c, b + n], 1), np.stack([b + n, c, c + n], 1)])
    return Mesh(p.reshape(-1, 3), g)


tray = Tray()


def tile():
    roi = tray.project(K, G, (720, 1280))
    x, y, a, b = roi
    x = max(x - 40, 0)
    y = max(y - 40, 0)
    a = min(a + 40, 1280)
    b = min(b + 40, 720)
    roi = (x, y, a, b)
    v, u = np.mgrid[y:b, x:a]
    uv = np.dstack([u + 0.5, v + 0.5])
    c = (tray.center - G[:3, 3]) @ G[:3, :3] @ K.T
    dirs = np.dstack([u + 0.5, v + 0.5, np.ones_like(u)]) @ np.linalg.inv(K).T
    d = (tray.center[2] - G[2, 3]) / (dirs @ G[2, :3])
    xy = G[:2, 3] + d[..., None] * (dirs @ G[:2, :3].T)
    return SimpleNamespace(roi=roi, uv=uv, shape=v.shape, dirs=dirs, c=c[:2] / c[2], T=G, d=d, xy=xy)


def observe(tile, d, tag, seed, i):
    altered, r, extrinsic = disturb(d, tile, blocks[tag], np.random.default_rng([seed, i, 522]))
    z = np.where(np.isfinite(altered), altered, np.nan)
    xyz = z[..., None] * (r @ extrinsic[:3, :3].T) + extrinsic[:3, 3]
    return xyz, extrinsic, altered, r
