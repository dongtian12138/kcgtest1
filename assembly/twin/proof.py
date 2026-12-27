"""Static views on either side of the 8 mm test lift. No weighing gate or per-finger force."""

from functools import cache

import mujoco as mj
import numpy as np
import scipy.ndimage as nd

from . import camera as o
from . import rays
from .arm import H_B, G, flip, inv, tf
from .camera import shadow
from .design import SEED
from .dynamics import frame, rig_for
from .sensor import blocks, disturb

HOME = np.array([0.669, 0.574, 0.668])


@cache
def model():
    return rig_for(True, True, 1920, 0, 10.0, 0.00005)[0]


def fk(q):
    m = model()
    d = mj.MjData(m)
    d.qpos[: len(q)] = q
    mj.mj_kinematics(m, d)
    return d


def encode(x, arm=0.00005, digit=0.001):
    return np.r_[arm * np.rint(x[:7] / arm), digit * np.rint(x[7:15] / digit)]


def payload(x):
    d = fk(x)
    return frame(d, "instrumented_tool") @ flip, frame(d, "ring")


class View:
    def __init__(self, q):
        self.tile = o.tray_roi()
        self.q = encode(q)
        d = fk(q)
        self.occlusion = shadow(self.tile, G, d, False)
        self.cover = np.minimum(self.occlusion, self.tile.d)

    def draw(self, parts, cable=True, debug=False, lead=None):
        tile = self.tile
        v = np.broadcast_to(np.inf, tile.shape)
        if parts is not None:
            b, n = parts
            u = rays.usd("body").depth(tile, inv(b) @ G) if b is not None else v
            w = rays.usd("nut").depth(tile, inv(n) @ G) if n is not None else v
            z = o.harness(lead).depth(tile, inv(b) @ G) if cable and b is not None else v
        else:
            u = w = z = v
        mix = np.minimum(np.minimum(u, w), np.minimum(z, self.cover))
        if debug:
            return mix, [mix == a for a in [u, w, z, self.cover]]
        return mix

    def capture(self, d, i, j, noise):
        # One calibration per scene. Repeated timestamps use new read noise/holes.
        shared = np.random.default_rng([SEED, i, 522]).uniform(-1.0, 1.0, 11)
        rng = np.random.default_rng([SEED, i, j, 742])

        class Draw:
            def uniform(self, *a):
                b = shared.copy()
                b[1] = rng.uniform(-1.0, 1.0)
                return b

            def normal(self, *a, **k):
                return rng.normal(*a, **k)

            def random(self, *a, **k):
                return rng.random(*a, **k)

        z, r, c = disturb(d, self.tile, blocks[noise], Draw())
        return z, r, c, self.q.copy()


def read(z, dirs, calib, q, detail=False):
    # This function sees only encoder angles, camera depth and nominal calibration.
    # FK for self-occlusion receives no object state.
    assert len(q) == 15
    d = fk(q)
    wrist = frame(d, "frozen_hand") @ H_B @ flip
    from types import SimpleNamespace

    tile = SimpleNamespace(dirs=dirs, shape=z.shape)
    robot = shadow(tile, calib, d, False)
    mask = (z + 1.3 < nd.minimum_filter(robot, size=3)) & np.isfinite(z)
    points = z[mask, None] * (dirs[mask] @ calib[:3, :3].T) + calib[:3, 3]
    rel = (points - wrist[:3, 3]) @ wrist[:3, :3]
    a = np.hypot(rel[:, 0], rel[:, 1])
    section = (a <= 25.0) & (rel[:, 2] > -1.0) & (rel[:, 2] < 33.0)
    if detail:
        return rel[section], mask, section
    return rel[section]


class Window(View):
    # Crop at the predicted hand center. No part pose used for the ROI.
    def __init__(self, q):
        self.q = encode(q)
        H = frame(fk(self.q), "frozen_hand") @ H_B @ flip
        self.center = H[:3, 3]
        roi = rays.Tile(inv(H @ tf([0, 0, 15.0])) @ G, 42)
        tile = self.tile = roi
        tile.d = (o.tray.tray.center[2] - G[2, 3]) / (tile.dirs @ G[2, :3])
        tile.T = G
        d = fk(q)
        self.occlusion = shadow(tile, G, d, False)
        self.cover = np.minimum(self.occlusion, tile.d)


def fit(points, radius):
    # Suppress outliers by a robust circular fit with a weak lateral prior.
    if len(points) < 45:
        return None
    d = np.zeros(2)
    for _ in range(5):
        v = points - d
        r = np.linalg.norm(v, axis=1)
        u = v / np.maximum(r, 0.1)[:, None]
        e = r - radius
        a = 1.0 / (1.0 + (e / 0.4) ** 2)
        b = (u * a[:, None]).T
        s = b @ u
        d += np.linalg.solve(s + np.eye(2) * 0.1, b @ e)
    inliers = abs(e) < 0.65
    bins = np.histogram(np.arctan2(v[inliers, 1], v[inliers, 0]), np.linspace(-np.pi, np.pi, 25))[0]
    return dict(
        x=d[0],
        y=d[1],
        lateral=np.linalg.norm(d),
        n=len(points),
        inliers=int(inliers.sum()),
        sectors=int(np.count_nonzero(bins >= 3)),
        constraint=np.linalg.eigvalsh(s)[0] / len(points),
    )


def shell(p):
    if not np.isfinite(p).all() or len(p) < 160:
        return dict(status="NO_SHELL", n=len(p))
    r = np.linalg.norm(p[:, :2], axis=1)
    # Back annulus well outside a 5 mm lead, inside the 18.4 mm body.
    band = p[(r > 9.0) & (r < 15.8) & (p[:, 2] > 27.0) & (p[:, 2] < 33.0), 2]
    if len(band) < 90:
        return dict(status="NO_BACK", back=len(band))
    z = np.median(band)
    width = np.median(np.abs(band - z))
    s = dict(back=len(band), z=z, mad=width)
    if not 29.0 <= z <= 32.5 or width > 0.45:
        return dict(s, status="BACK")
    # Register the exposed side of the same shell. Do not estimate from the
    # loose nut, which has axial play independent of the gripped body.
    body = p[(r >= 16.0) & (r <= 20.8) & (p[:, 2] > z - 8.0) & (p[:, 2] < z - 4.5), :2]
    a = fit(body, 18.4)
    if not a:
        return dict(s, status="NO_BAND", n=len(body))
    s.update(a)
    if a["sectors"] < 4 or a["constraint"] < 0.04 or a["inliers"] < 45 or a["lateral"] > 1.5:
        return dict(s, status="BAND")
    # A separate collar check is a veto, not a height observation.
    count = int(np.count_nonzero((r > 21.0) & (r < 24.9) & (p[:, 2] > z - 21.0) & (p[:, 2] < z - 13.0)))
    return dict(s, status="SEEN" if count >= 110 else "COLLAR", collar=count)


def judge(a, b, arm):
    if not (6.5 <= arm <= 9.5):
        return dict(reason="PROOF_TRAVEL")
    if a["status"] != "SEEN":
        return dict(reason="A_" + a["status"])
    if b["status"] != "SEEN":
        return dict(reason="B_" + b["status"])
    dz = b["z"] - a["z"]
    dc = np.hypot(b["x"] - a["x"], b["y"] - a["y"])
    return dict(reason="CONSISTENT" if abs(dz) <= 0.30 and dc <= 0.35 else "DRIFT", dz=dz, dr=dc)


D = [8, 10, 13]


def capture(t, q, i, j, wire, condition):
    # Only the renderer can see the full state. Window.center and q in the
    # returned packet use rounded arm and finger readings, not object poses.
    x = Window(q)
    z = x.draw(payload(q), wire, lead=t.s.lead_deg)
    image = x.capture(z, i, j, condition)
    o.image(t, "proof" + str(j), *image[:3])
    return x.center.copy(), image


def confirmed(a, b, reference):
    q0, q1 = a[1][-1][D], b[1][-1][D]
    deflection = reference - q1
    delta = np.max(abs(q1 - q0))
    enc = bool(
        np.min(deflection) >= 0.002
        and np.max(deflection) <= 0.009
        and delta <= 0.0031
        and np.min(q1 - HOME) >= 0.034
        and np.max(q1 - HOME) <= 0.061
    )
    s0, s1 = [shell(read(*x[1])) for x in [a, b]]
    distance = np.linalg.norm(b[0] - a[0])
    v = judge(s0, s1, distance)
    return dict(
        proof_optical=v["reason"],
        proof_encoder=enc,
        proof_dq=delta,
        proof_min=float(np.min(deflection)),
        proof_max=float(np.max(deflection)),
        proof_hand=distance,
        proof_dz=v.get("dz"),
        proof_dr=v.get("dr"),
        proof_seen=bool(v["reason"] == "CONSISTENT"),
    )
