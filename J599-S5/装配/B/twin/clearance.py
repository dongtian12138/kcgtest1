"""Arm and hand obstacle checks. The deforming cable is evaluated by
finish/loom_clear.py from independent material and kinematic records."""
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
            assert a.shape == (int(v.samples), 44)
            runs.append(a[:, :31])
            stage.extend([v.stage] * len(a))
        if policy and "entry_" + policy in f:
            x = f["entry_" + policy]
            runs.append(x)
            stage.extend(["entry"] * len(x))
        poses = np.vstack(runs)
    assert np.isfinite(poses).all() and len(poses) == len(stage)
    dt = np.diff(poses[:, 0])
    assert dt.min() > 0 and dt.max() <= 0.05001 and poses.shape[1] == 31
    return poses, np.array(stage)


@cache
def rig_data():
    return rig_for(False, True, 1920, 0, 10.0, 1.0e-6)[0]


def transforms(v):
    m = rig_data()
    d = mj.MjData(m)
    # Reserve 0 for iiwa base, then arm segments 1..7, then the thirteen CAD surface groups.
    rows = np.r_[2:9,9,11,12,13,16,17,20,21,22,14,18,23,15]
    assert [m.body(k).name for k in rows] == ["iiwa_link_" + str(j) for j in range(1, 8)] + [
        "frozen_hand"
    ] + list(meta["frozen_hand_links"])[1:]
    a = np.broadcast_to(np.eye(4), (len(v), 22, 4, 4)).copy()
    for i, r in enumerate(v):
        d.qpos[:] = r[1:]
        mj.mj_kinematics(m, d)
        a[i, 1:21, :3, :3] = d.xmat[rows].reshape(-1, 3, 3)
        a[i, 1:21, :3, 3] = d.xpos[rows]
        a[i, -1, :3, :3] = d.xmat[25].reshape(3, 3)
        a[i, -1, :3, 3] = d.xpos[25]
    return a


class LinkMap:
    def __init__(self, name):
        self.v, faces = surface("finger_" + name)
        self.f = faces.astype(np.int64)
        self.low, self.high = self.v.min(0), self.v.max(0)
        self.tree = igl.AABB()
        self.tree.init(self.v, self.f)

@cache
def maps():
    return {k: LinkMap(k) for k in meta["frozen_hand_links"]}


PAYLOAD_R=24.01  # mm, rounded outwards from the original coupling ring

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
        if ids_by_name[k] < ids_by_name[j]
        # A connected Clevis, pins, mating brackets and the return bar
        # legitimately touch within each chain. Test all cross-digit pairs,
        # plus the moving tips against the palm and the arm.
        and ((k.startswith("f") and j.startswith("f") and k[1]!=j[1]) or
             (k=="handbase_link" and j in ("f1Link3","f2Link2","f3Link3")))
    ]
    a.objects.update(carried=fcl.CollisionObject(fcl.Cylinder(PAYLOAD_R, 31.00)))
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
    box['carried']=corners(A[:,21],np.array([0.,0.,15.50]),np.array([PAYLOAD_R,PAYLOAD_R,15.50]))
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
        for j in range(1, 21):
            p = h[j]
            a.link[ids[j]].setTransform(T(p[:3, :3], p[:3, 3]))
        p = h[8] @ w
        a.obstacles["wrist"].setTranslation(p[:3, 3])
        p = h[21]
        a.objects["carried"].setTransform(T(p[:3, :3], p[:3, 3] + p[:3, 2] * 15.50))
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

