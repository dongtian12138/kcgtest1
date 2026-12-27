"""Retrospective sampling of arm, wrist, payload, moving fingers and a fixed cable exit.
This discrete mesh veto neither detects every intersample collision nor models the cable tail."""

import json
import time
from collections import Counter
from functools import cache

import igl
import mujoco as mj
import numpy as np
import pandas as pd

from .arm import B_W, H_B, Arm, G, Scene, flip
from .data import metadata as meta
from .data import roster, surface
from .dynamics import rig_for


@cache
def links():
    boxes = []
    for name in roster[:8]:
        v, _ = surface("link_" + name)
        boxes.append((name, (v.max(0) + v.min(0)) / 2.0, (v.max(0) - v.min(0)) / 2.0))
    return boxes


def layout(z, lead, r, az, step=1.0, extent=175.0):
    # Piecewise straight, quarter circle, straight. Unit-speed parameterization.
    u = lead + r * np.pi / 2.0
    length = u + (extent - r)
    s = np.linspace(0.0, length, int(np.ceil(length / step)) + 1)
    a = np.clip((s - lead) / r, 0, np.pi / 2)
    rho = r * (1.0 - np.cos(a)) + np.maximum(s - u, 0.0)
    v = z - np.minimum(s, lead) - r * np.sin(a)
    az = np.radians(np.array(az).reshape(-1, 1))
    q = np.stack([np.cos(az) * rho, np.sin(az) * rho, np.broadcast_to(v, (len(az), len(s)))], axis=2)
    return q, s


def gap(p, c, r):
    # Exact distance outside axis-aligned boxes. The receiver cylinder is
    # conservatively enclosed by a box. Negative depths are only used for spheres.
    if np.ndim(r) == 0:
        return np.linalg.norm(p - c, axis=-1) - r
    return np.linalg.norm(np.maximum(0.0, abs(p - c) - r), axis=-1)


def bound(T, objects, shape, step, pad):
    # Broad phase bounds by an enclosing sphere of the sampled centerline.
    v = shape.reshape(-1, 3)
    o = (v.max(0) + v.min(0)) * 0.5
    R = np.linalg.norm(v - o, axis=1).max()
    src = T[:, :3, :3] @ o + T[:, :3, 3]
    result = {}
    for name, c, r in objects:
        rough = gap(src, np.array(c), r) - R
        idx = np.where(rough < 25.0 + pad + step * 0.5)[0]
        # If the whole shape is distant, a 25 mm lower bound suffices.
        minima = np.full(len(shape), 25.0 + pad + step * 0.5)
        for j in range(0, len(idx), 24):
            x = T[idx[j : j + 24]]
            p = (v @ x[:, :3, :3].transpose(0, 2, 1) + x[:, :3, 3][:, None]).reshape(
                len(x), *shape.shape
            )
            minima = np.minimum(minima, gap(p, np.array(c), r).min(axis=(0, 2)))
        result[name] = minima - pad - step * 0.5
    return result


def environment(cfg):
    # Fit a world-aligned box to the full socket including all flange corners.
    frame = np.asarray(cfg["socket"], dtype=float)
    if (
        frame.shape != (4, 4)
        or not np.isfinite(frame).all()
        or np.max(abs(frame[:3, :3].T @ frame[:3, :3] - np.eye(3))) > 1.0e-10
    ):
        raise ValueError("插座位姿无效")
    if not np.isfinite(cfg["table"]):
        raise ValueError("工作台高度无效")
    xyz = surface("socket")[0] @ frame[:3, :3].T + frame[:3, 3]
    center = .5*(xyz.min(0)+xyz.max(0))
    extents = .5*np.ptp(xyz,axis=0)+1.e-9
    return [
        ("table", [550.0, 0.0, cfg["table"] - 40.0], [400.0, 450.0, 40.0]),
        ("fixture", [550.0, 185.0, 220.0], [70.0, 70.0, 20.0]),
        ("receptacle", center, extents),
        ("global", G[:3, 3], 45.0),
    ]


def read(folder, policy):
    record = pd.read_csv(folder / "history.csv")
    with np.load(folder / "coordinates.npz", allow_pickle=False) as f:
        runs = []
        stage = []
        for i, v in enumerate(record.itertuples()):
            a = f["stage_" + str(i)]
            assert a.shape == (int(v.samples), 38)
            runs.append(a[:, np.r_[0:23, 36:38]])
            stage.extend([v.stage] * len(a))
        if policy and "entry_" + policy in f:
            x = f["entry_" + policy]
            runs.append(x)
            stage.extend(["entry"] * len(x))
        poses = np.vstack(runs)
    assert np.isfinite(poses).all() and len(poses) == len(stage)
    dt = np.diff(poses[:, 0])
    assert dt.min() > 0 and dt.max() <= 0.05001 and poses.shape[1] == 25
    return poses, np.array(stage)


@cache
def rig_data():
    return rig_for(False, True, 1920, 0, 10.0, 1.0e-6)[0]


def transforms(v):
    m = rig_data()
    d = mj.MjData(m)
    # Reserve 0 for iiwa base, then arm segments 1..7, then the nine hand pieces.
    rows = np.arange(2, 18)
    assert [m.body(k).name for k in rows] == ["iiwa_link_" + str(j) for j in range(1, 8)] + [
        "frozen_hand"
    ] + list(meta["frozen_hand_links"])[1:]
    a = np.broadcast_to(np.eye(4), (len(v), 18, 4, 4)).copy()
    for i, r in enumerate(v):
        d.qpos[:] = r[1:]
        mj.mj_kinematics(m, d)
        a[i, 1:17, :3, :3] = d.xmat[2:18].reshape(-1, 3, 3)
        a[i, 1:17, :3, 3] = d.xpos[2:18]
        a[i, -1, :3, :3] = d.xmat[19].reshape(3, 3)
        a[i, -1, :3, 3] = d.xpos[19]
    return a


def relative(a, b):
    c = np.broadcast_to(np.eye(4), a.shape).copy()
    R = a[:, :3, :3].transpose(0, 2, 1)
    c[:, :3, :3] = R @ b[:, :3, :3]
    c[:, :3, 3] = (R @ (b[:, :3, 3] - a[:, :3, 3])[:, :, None])[:, :, 0]
    return c


class LinkMap:
    def __init__(self, name):
        self.v, faces = surface("finger_" + name)
        self.f = faces.astype(np.int64)
        self.low, self.high = self.v.min(0), self.v.max(0)
        self.tree = igl.AABB()
        self.tree.init(self.v, self.f)

    def lower(self, local, step):
        # At each pose a point is provably outside the link box. If any part of
        # the curve were contained inside, its path to that point would intersect.
        outside = np.maximum(local[:, -1] - self.high, self.low - local[:, -1]).max(axis=1)
        if (outside <= 0.0).any():
            w = np.maximum(local - self.high, self.low - local).max(axis=(1, 2))
            if (w <= 0.0).any():
                return -1.0
        broad = np.linalg.norm(
            np.maximum(0.0, np.maximum(self.low - local, local - self.high)), axis=2
        ).min()
        if broad >= 25.0:
            return broad - 0.5 * step

        def search(lo, hi):
            j = (lo + hi) // 2
            d = np.sqrt(self.tree.squared_distance(self.v, self.f, np.ascontiguousarray(local[j]))[0])
            delta = np.linalg.norm(local[lo:hi] - local[j], axis=2)
            a = np.min(d - delta)
            if a > 8.0 or hi - lo == 1:
                return a
            # One intersecting sample suffices to reject, but retain a true lower bound.
            if np.min(d) <= 5.0:
                return 0.0
            return min(search(lo, j), search(j, hi))

        return search(0, len(local)) - 0.5 * step


@cache
def maps():
    return {k: LinkMap(k) for k in meta["frozen_hand_links"]}


def cable(poses, angle=150.0, length=250.0, *, cfg):
    # Same physical lead, arc and sighted segment as the optical occluder.
    pts, s = layout(-31.0134, 30.0, 80.0, [angle], 2.5, 80.0 + length - 30.0 - 80.0 * np.pi / 2)
    assert abs(s[-1] - length) < 1.0e-5
    ds = float(np.diff(s).max())
    T = poses[:, -1] @ flip
    scores = bound(T, environment(cfg), pts, ds, 0.0)
    for i, obj in enumerate(links()):
        scores.update(bound(relative(poses[:, i], T), [obj], pts, ds, 0.0))
    C = relative(poses[:, 8] @ H_B, T)
    scores.update(bound(C, [("wrist", B_W[:3, 3], 38.0)], pts, ds, 0.0))
    scores = {k: float(v[0]) for k, v in scores.items()}
    for i, (k, v) in enumerate(maps().items()):
        c = relative(poses[:, 8 + i], T)
        local = pts[0] @ c[:, :3, :3].transpose(0, 2, 1) + c[:, None, :3, 3]
        scores[k] = v.lower(local, ds)
    return scores


PAYLOAD_R=23.68  # mm, rounded outwards from the original coupling ring

@cache
def scene_data():
    a = Scene(Arm())
    ids = list(a.link)
    fcl = a.fcl
    # Include non-parental pairs inside the hand as well as the arm checks.
    ids_by_name = {k: i for i, k in enumerate(ids)}
    m = rig_data()
    hand = [
        (k, j)
        for k in ids[8:]
        for j in ids[8:]
        if ids_by_name[k] < ids_by_name[j] and m.body_parentid[ids_by_name[j] + 1] != ids_by_name[k] + 1
    ]
    a.objects.update(carried=fcl.CollisionObject(fcl.Cylinder(PAYLOAD_R, 31.0134)))
    # Fingers have intended contact, their collision with plug is assessed in the simulation.
    other = [("carried", x) for x in ids[:9] + ["global", "wrist", "support"]]
    pre = [("carried", "table"), ("carried", "receptacle")]
    return a, ids, a.pairs + hand + other, pre


def candidates(A, stage, cfg, ids, objects, fixed, pre, w, cylinder):
    """Eliminate separated boxes in batches. Use exactly the previous FCL
    models on all remaining samples and all marked pairs. No assumption on
    velocities or small steps, including across changes of phase."""
    if not np.isfinite(A).all():
        raise ValueError("non-finite kinematic transform")
    def corners(T, center, size):
        R=T[..., :3, :3]
        c=T[..., :3, 3]+R@center
        e=np.abs(R)@size
        return c-e, c+e
    def mesh(T,name):
        v,_=surface(name)
        lo,hi=v.min(axis=0),v.max(axis=0)
        return corners(T,(lo+hi)*.5,(hi-lo)*.5)
    def sphere(c,r):
        return c-r,c+r

    box={key:mesh(A[:,j],"link_"+key) for j,key in enumerate(ids)}
    box['wrist']=sphere((A[:,8]@w)[:,:3,3],38.)
    box['global']=sphere(objects['global'].getTranslation(),45.)
    box['support']=sphere(objects['support'].getTranslation(),np.array([70.,70.,20.]))
    box['table']=sphere(objects['table'].getTranslation(),np.array([400.,450.,40.]))
    box['carried']=corners(A[:,17],np.array([0.,0.,15.5067]),np.array([PAYLOAD_R,PAYLOAD_R,15.5067]))
    rs=np.array(cfg['socket'])
    box['receptacle']=(corners(rs,np.array([0.,0.,-16.]),np.array([23.5,23.5,16.]))
                     if cylinder else mesh(rs,'socket'))
    early=np.array([tag in ('weigh','lift','lift_ready','carry','ready') or
                    tag.startswith(('show','picture','route')) for tag in stage],dtype=bool)
    # Small roundoff guard in millimetres.
    pairs=fixed+pre
    flags=np.ones((len(A),len(pairs)),dtype=bool,order='F')
    for j,(a,b) in enumerate(pairs):
        l,h=box[a]
        u,v=box[b]
        for k in range(3):
            flags[:,j]&=(l[...,k]<=v[...,k]+1e-6)&(u[...,k]<=h[...,k]+1e-6)
        if j>=len(fixed):flags[:,j]&=early
    return flags.T

def collisions(A, stage, cfg, broad=True):
    a, ids, fixed, pre = scene_data()
    f = a.fcl
    T = f.Transform
    w = H_B @ B_W
    b = np.array(cfg["socket"])
    a.obstacles["table"].setTranslation(np.array([550.0, 0.0, cfg["table"] - 40.0]))
    a.obstacles["receptacle"].setTransform(T(b[:3, :3], (b @ np.array([0.0, 0.0, -16.0, 1.0]))[:3]))
    a.objects["iiwa_link_0"].setTransform(T(np.eye(3), np.zeros(3)))
    hit = Counter()
    first = ""
    if broad:
        flags=candidates(A,stage,cfg,ids,a.objects,fixed,pre,w,
                         a.obstacles['receptacle'] is a.objects['receptacle'])
        jobs=fixed+pre
    for i, h in enumerate(A):
        for j in range(1, 17):
            p = h[j]
            a.link[ids[j]].setTransform(T(p[:3, :3], p[:3, 3]))
        p = h[8] @ w
        a.obstacles["wrist"].setTranslation(p[:3, 3])
        p = h[17]
        a.objects["carried"].setTransform(T(p[:3, :3], p[:3, 3] + p[:3, 2] * 15.5067))
        # A round outer bound is useful only where a gap is intended.
        pairs = fixed
        if stage[i] in ("weigh", "lift", "lift_ready", "carry", "ready") or stage[i].startswith(
            ("show", "picture", "route")
        ):
            pairs = fixed + pre
        if broad:
            pairs=(jobs[r] for r in np.flatnonzero(flags[:,i]))
        for k, j in pairs:
            if f.collide(a.objects[k], a.objects[j], a.req, f.CollisionResult()):
                hit[k + "_" + j] += 1
                if not first:
                    first = stage[i] + "_" + k + "_" + j
    return dict(first=first, hits=sum(hit.values()), events=json.dumps(dict(hit), sort_keys=True))


def check(folder, policy, wire):
    tic = time.perf_counter()
    cfg = json.loads((folder / "parameters.json").read_text())
    poses, stage = read(folder, policy)
    T = transforms(poses)
    bits = collisions(T, stage, cfg)
    x = dict(
        n=len(stage),
        arm_count=len(stage) - int(sum(stage == "entry")),
        max_dt=np.diff(poses[:, 0]).max(),
        max_dq_deg=np.rad2deg(abs(np.diff(poses[:, 1:8], axis=0)).max()),
        displacement=np.linalg.norm(np.diff(poses[:, 16:19], axis=0), axis=1).max(),
        **bits,
    )
    if wire:
        z = cable(T, angle=cfg["lead_deg"], cfg=cfg)
        x.update(block=min(z, key=z.get), lower=min(z.values()), cable=json.dumps(z, sort_keys=True))
    x["seconds"] = time.perf_counter() - tic
    return x
