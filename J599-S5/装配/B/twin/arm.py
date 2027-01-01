"""Seven revolute joints. Millimetres, radians, then degrees only where named.
Arm/obstacle and wrist/fixture checks happen on the sampled path."""

import fcl
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .data import DATA, config, roster, surface
from .data import metadata as meta

poses = config("paths")["stations"]
pars = config("parameters")


def mm(a):
    h = np.asarray(a, float).copy()
    h[:3, 3] *= 1000.0
    return h


def tf(x=(0.0, 0.0, 0.0), r=None):
    h = np.eye(4)
    h[:3, 3] = x
    if r is not None:
        h[:3, :3] = np.asarray(r).reshape((3, 3))
    return h


def rot(r):
    return tf(r=Rotation.from_euler("XYZ", r, degrees=True).as_matrix())


def inv(h):
    p = h[:3, :3].T
    return tf(-p @ h[:3, 3], p)


def error(h, desired):
    r = Rotation.from_matrix(desired[:3, :3] @ h[:3, :3].T).as_rotvec()
    return np.r_[desired[:3, 3] - h[:3, 3], r]


flip = np.diag([-1.0, 1.0, -1.0, 1.0])
G = mm(config("viewpoints")["camera_variants"]["original"]["camera"])
K = np.asarray(meta["wrist_K"])

B_W = inv(mm(meta["nominal_plug_at_wrist"])) @ mm(meta["world_from_wrist"])

H_B = mm(pars["hand_from_face"]) @ flip


def q_at(name):
    return np.array(poses[name]["q"][:7])


def xyz_to_pixel(t, p):
    x = inv(t) @ np.r_[p, 1]
    return np.r_[(K @ x[:3])[:2] / x[2], x[2]]


def incidence(h):
    v = G[:3, 3] - h[:3, 3]
    d = np.linalg.norm(v)
    return np.degrees(np.arccos(np.clip(v @ h[:3, 2] / d, -1.0, 1.0))), d


class Arm:
    def __init__(self):
        self.m = mj.MjModel.from_xml_path(str(DATA / "arm_g.xml"))
        self.d = mj.MjData(self.m)
        self.tool = self.m.body("instrumented_tool").id
        self.low, self.high = np.array([j["soft"] for j in pars["chain"]]).T
        self.J = np.empty((6, 7))

    def margin(self, q):
        return np.degrees(np.minimum(q - self.low, self.high - q)).min()

    def fk(self, q):
        self.d.qpos[:] = q
        mj.mj_kinematics(self.m, self.d)
        return tf(self.d.xpos[self.tool], self.d.xmat[self.tool]) @ flip

    def ik(self, q0, target, steps=38, damp=1.0, center=0.0, excess=0.5, tol=0.0001):
        q = q0.copy()
        for i in range(steps):
            h = self.fk(q)
            e = error(h, target)
            if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) * 100.0 < tol:
                return q
            mj.mj_comPos(self.m, self.d)
            j = self.J
            mj.mj_jac(self.m, self.d, j[:3], j[3:], h[:3, 3], self.tool)
            j[3:] *= 150.0
            e[3:] *= 150.0
            a = j @ j.T + np.eye(6) * damp**2
            dq = j.T @ np.linalg.solve(a, e)
            if center:
                z = center * np.sign(q) * np.maximum(np.abs(q) - np.radians(120.0), 0.0)
                dq += j.T @ np.linalg.solve(a, j @ z) - z
            q += dq * min(1.0, 0.17 / max(abs(dq).max(), 1e-15))
            if np.any(q < self.low - excess) or np.any(q > self.high + excess):
                return None

    def chain(self, q):
        h = self.fk(q)
        tr = {"iiwa_link_0": np.eye(4)}
        for i in range(1, 8):
            name = "iiwa_link_" + str(i)
            p = self.m.body(name).id
            tr[name] = tf(self.d.xpos[p], self.d.xmat[p])
        tr.update({n: h @ x for n, x in _fingers.items()})
        return h, tr


_fingers = {k: mm(d["body_from_link"]) for k, d in meta["frozen_hand_links"].items()}


def grid(a, b, step=0.02):
    return np.linspace(a, b, 1 + max(int(np.ceil(np.max(abs(b - a)) / step)), 1))


def twist(H, initial=0.0):
    r = H[:, :3, :3]
    delta = Rotation.from_matrix(r[:-1].transpose(0, 2, 1) @ r[1:]).as_rotvec()
    roll = np.degrees(delta[:, 2])
    return np.r_[initial, initial + np.cumsum(roll)]


class Scene:
    def __init__(self, arm):
        self.arm = arm
        self.fcl = fcl
        self.link = {}
        for name in roster:
            v, f = surface("link_" + name)
            b = fcl.BVHModel()
            b.beginModel(len(f), len(v))
            b.addSubModel(v, f)
            b.endModel()
            self.link[name] = fcl.CollisionObject(b)
        obs = {
            "table": (fcl.Box(800.0, 900.0, 80.0), [550.0, 0.0, 160.0]),
            "receptacle": (fcl.Cylinder(23.5, 32.0), [550.0, 185.0, 255.623]),
            "support": (fcl.Box(140.0, 140.0, 40.0), [550.0, 185.0, 220.0]),
            "global": (fcl.Sphere(45.0), G[:3, 3]),
            "wrist": (fcl.Sphere(38.0), [0.0, 0.0, 0.0]),
        }
        self.obstacles = {
            n: fcl.CollisionObject(geom, fcl.Transform(np.asarray(v, float)))
            for n, (geom, v) in obs.items()
        }
        self.req = fcl.CollisionRequest(num_max_contacts=1)
        ids = list(self.link)
        assert (
            ids[:8] == ["iiwa_link_" + str(i) for i in range(8)]
            and ids[8] == "handbase_link"
            and len(ids) == 21
        )
        self.pairs = [(ids[i], ids[j]) for i in range(8) for j in range(i + 2, 21)] + [
            (n, b) for n in ids for b in self.obstacles
        ]
        self.objects = dict(self.link, **self.obstacles)

    def screen(self, q, docking=False, plug=True):
        h, links = self.arm.chain(q)
        w = (h @ B_W)[:3, 3]
        g = G[:3, 3]
        low = h[2, 3] - 24.5 * np.linalg.norm(h[2, :2]) - 38.0 * max(0.0, h[2, 2])
        if plug and low < 209:
            return "low"
        if (
            plug
            and not docking
            and low < 277.0
            and np.linalg.norm(h[:2, 3] - [550.0, 185.0]) < (48.0 + 38.0 * np.linalg.norm(h[2, :2]))
        ):
            return "receiver"
        if w[2] < 280.0 or (np.linalg.norm(w[:2] - [550.0, 185.0]) < 65.0 and w[2] < 315.0):
            return "wrist_fixture"
        if min(np.linalg.norm(g - h[:3, 3]), np.linalg.norm(w - g)) < 100.0:
            return "cameras"
        fcl = self.fcl
        for n, s in self.link.items():
            a = links[n]
            s.setTransform(fcl.Transform(a[:3, :3], a[:3, 3]))
        self.obstacles["wrist"].setTransform(fcl.Transform(w))
        for a, b in self.pairs:
            if fcl.collide(self.objects[a], self.objects[b], self.req, fcl.CollisionResult()):
                return a + "_" + b
        return ""

    def verify(self, steps, docking=False, plug=True):
        for i, q in enumerate(steps):
            hit = self.screen(q, docking, plug)
            if hit:
                return hit, i
        return "", len(steps)
