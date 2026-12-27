"""One wrist camera before grasp, one global camera for tray and proof lift.
Raw depth with injected errors and calibration go to the estimators and the saved log."""

from functools import cache, lru_cache

import numpy as np

from . import rays, tray
from .arm import B_W, H_B, G, flip, inv
from .data import metadata as meta
from .data import roster, surface
from .dynamics import frame


def image(t, label, z, r, c):
    # An additional observation may request an earlier frame again, not another exposure.
    if label in t.images:
        for old, new in zip(t.images[label][:3], (z, r, c)):
            if not np.array_equal(old, new, equal_nan=True):
                raise RuntimeError("changed exposure")
    else:
        t.images[label] = (z, r, c, t.d.time)


@cache
def tray_roi():
    return tray.tile()


@lru_cache(maxsize=4)
def harness(angle):
    return tray.bundle(angle, radius=5.0)


@cache
def digits():
    meshes = {name: rays.Mesh(*surface("finger_" + name)) for name in meta["frozen_hand_links"]}
    return meshes


def mask(tile, camera, poses):
    d = np.full(tile.shape, np.inf)
    for k, m in digits().items():
        d = np.minimum(d, m.depth(tile, inv(poses[k]) @ camera))
    return d


def hand_links(d):
    return {k: frame(d, "frozen_hand" if k == "handbase_link" else k) for k in digits()}


@cache
def robot_arm():
    meshes = {name: rays.Mesh(*surface("link_" + name)) for name in roster[:8]}
    return meshes


def sphere(tile, T, center, r):
    # Positive ray under calibrated perspective projection.
    p = (center - T[:3, 3]) @ T[:3, :3]
    dot = tile.dirs @ p
    norm = (tile.dirs**2).sum(axis=2)
    d = dot * dot - norm * (p @ p - r * r)
    return np.where((d > 0.0) & (dot > 0.0), (dot - np.sqrt(np.maximum(0.0, d))) / norm, np.inf)


def shadow(tile, camera, d, wrist):
    u = mask(tile, camera, hand_links(d))
    for k, m in robot_arm().items():
        H = np.eye(4) if k == "iiwa_link_0" else frame(d, k)
        u = np.minimum(u, m.depth(tile, inv(H) @ camera))
    if wrist:
        return np.minimum(u, sphere(tile, camera, G[:3, 3], 45.0))
    w = frame(d, "frozen_hand") @ H_B @ B_W
    return np.minimum(u, sphere(tile, camera, w[:3, 3], 38.0))


def detect_tray(t, seed, i, condition, cable, current):
    tile = tray_roi()
    b, n = current[:2]
    T = inv(b) @ G
    depth = np.minimum(tile.d, rays.usd("body").depth(tile, T))
    depth = np.minimum(depth, rays.usd("nut").depth(tile, inv(n) @ G))
    if cable:
        depth = np.minimum(depth, harness(t.s.lead_deg).depth(tile, T))
    if current is not None:
        depth = np.minimum(depth, current[2])
    xyz, c, z, r = tray.observe(tile, depth, condition, seed, i)
    image(t, "tray", z, r, c)
    base = tray.estimate(xyz, c[:3, 3])
    if "position" not in base:
        return None, base["status"]
    return np.array(base["position"]), "PLAIN"


def tray_view(t, seed, i, condition, cable):
    tile = tray_roi()
    initial = shadow(tile, G, t.d, False)
    b = frame(t.d, "instrumented_tool") @ flip
    n = frame(t.d, "ring") if t.s.split else b
    return detect_tray(t, seed, i, condition, cable, current=(b, n, initial))
