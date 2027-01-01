"""Plan a feasible grasp-to-socket route from two observed poses, budgeting cable roll."""

import numpy as np
from scipy.spatial.transform import Rotation

from .arm import (
    H_B,
    Arm,
    Scene,
    error,
    flip,
    grid,
    inv,
    q_at,
    rot,
    tf,
    twist,
)


def delta(q, phase, reference):
    q = q.copy()
    q[-1] += np.radians(phase - reference)
    return q


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def az(h):
    return np.degrees(np.arctan2(-h[1, 0], h[0, 0]))


def minjerk(path, limit=0.15):
    return 1.875 * sum(abs(b - a).max() for a, b in zip(path[:-1], path[1:])) / limit


def stack(path, step=0.02):
    return np.concatenate(
        [grid(a, b, step)[:-1] for a, b in zip(path[:-1], path[1:])] + [path[-1][None, :]]
    )


def roll_stats(A, arm, initial=0.0):
    h = np.array([arm.fk(x) for x in A])
    u = twist(h, initial)
    return dict(
        twist_end=float(u[-1]), twist_peak=float(np.max(abs(u))), gross=float(np.abs(np.diff(u)).sum())
    )


class Plan:
    def __init__(self, lift):
        self.arm = Arm()
        self.scene = Scene(self.arm)
        self.step = 0.018
        self.phi = -180.0
        self.lift = lift
        self.g = [lift]
        self.setup = [
            dict(
                hit="",
                n=0,
                seconds=0.0,
                margin=self.arm.margin(lift),
                twist_end=0.0,
                twist_peak=0.0,
                gross=0.0,
            )
        ]

    def pose(self, T, deg, seed=0):
        # choose a nearby waypoint, then approach +15 mm, then +3 mm.
        x = delta(q_at("lift"), deg + 25.0, 0.0)
        if seed:
            x[0] += 0.40 * seed
            x[2] -= 0.73 * seed
            x[6] -= 0.18 * seed
        pivot = tf([430.0, 75.0, 330.0]) @ rot([180, 0.0, deg])
        p = self.arm.ik(x, pivot, steps=56, excess=0.9)
        if p is None or self.arm.margin(p) < 1.5:
            return
        h = T.copy()
        h[2, 3] += 12.0
        q = self.arm.ik(p, h)
        if q is None or self.arm.margin(q) < 1.5:
            return
        z = self.arm.ik(q, T)
        if z is None or self.arm.margin(z) < 1.5:
            return
        return [self.g[0], p, q, z]

    def solve(self, T, views=1, clearance=5.0, detailed=False):
        a = self.arm
        sc = self.scene
        base = self.setup[int(views > 1)]
        if base["hit"]:
            return dict(status="VIEW_" + base["hit"])
        # Neutral wrist pose dictated by the measured normal. No keyed roll is supplied.
        phase = wrap(az(T))
        angles = sorted(
            [phase + 360 * j for j in range(-2, 2) if -398.0 < phase + 360 * j < 15.0],
            key=lambda v: abs(v - self.phi),
        )
        seen = []
        best = None
        for angle in angles:
            for seed in (
                [0, 1, -1, 1.2, -1.2, -1.3, 1.3] if angle < -344.0 or angle > -40.0 else [0, 1, -1]
            ):
                path = self.pose(T, angle, seed)
                if path is None:
                    continue
                u = stack(path[:-1], self.step)
                v = grid(path[-2], path[-1], min(0.005, self.step))
                hit, n = sc.verify(u)
                if not hit:
                    hit, k = sc.verify(v, docking=True)
                    n += k
                if hit:
                    seen.append(hit)
                    continue
                R = roll_stats(np.vstack([u, v]), a, base["twist_end"])
                R["twist_peak"] = max(R["twist_peak"], base["twist_peak"])
                R["gross"] += base["gross"]
                m = min(base["margin"], min(a.margin(q) for q in path))
                e = error(a.fk(path[-1]), T)
                endpoints = []
                for d in [-clearance, clearance]:
                    e0 = T @ rot([0.0, 0.0, d])
                    q = a.ik(path[-1], e0)
                    if (
                        q is None
                        or a.margin(q) < 0.5
                        or sc.verify(grid(path[-1], q, min(0.005, self.step)), docking=True)[0]
                    ):
                        break
                    endpoints.append(a.margin(q))
                if len(endpoints) < 2:
                    seen.append("scan")
                    continue
                ok = dict(
                    status="OK",
                    branch=angle,
                    seed=seed,
                    margin_deg=m,
                    scan_margin_deg=min(endpoints),
                    checks=n + base["n"],
                    time_axis_bound_s=minjerk(path) + base["seconds"],
                    center_err_mm=np.linalg.norm(e[:3]),
                    rot_err_deg=np.linalg.norm(e[3:]) * 180.0 / np.pi,
                    **R,
                )
                if detailed:
                    ok["path"] = np.array(path)
                ok["q0"] = path[-1]
                if best is None or ok["twist_peak"] < best["twist_peak"]:
                    best = ok
                break
            if best is not None and best["twist_peak"] < 172:
                break
        return best if best is not None else dict(status=("ROUTE_" + seen[0]) if seen else "NO_IK")


def observe(plug, socket):
    return socket @ tf([0.0, 0.0, 3.0]) @ flip @ inv(plug)


def pose(v):
    h = np.eye(4)
    h[:3, 3] = v[:3]
    h[:3, :3] = Rotation.from_euler("XYZ", v[3:], degrees=True).as_matrix()
    return h


CENTER = tf([550.0, 185.0, 272.0])


def rounded(v, r, t):
    if r == 0:
        return v.copy()
    step = np.r_[np.full(3, r), np.full(3, t)]
    return np.rint(v / step) * step


def plan_observation(ghat, what, gviews, step_plan, xyz, deg):
    gh = pose(rounded(ghat, xyz, deg))
    wh = CENTER @ pose(rounded(what, xyz, deg))
    cmd = observe(gh, wh)
    # This function has no inputs containing references.
    sol = step_plan.solve(cmd, views=gviews, detailed=True)
    return sol, H_B @ gh @ flip
