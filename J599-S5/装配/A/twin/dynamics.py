"""Native motion integration. Nothing in this process has a robot transport or an actuator driver."""

import copy
import ctypes as c
import os
import time
from dataclasses import asdict, dataclass, field
from functools import cache, lru_cache

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from .arm import H_B, Arm, flip, inv, rot, tf
from .build import compile_unit
from .data import CAPTURES, ROOT, config
from .data import plan as VIEWS

P = config("hand")


def position(H):
    return np.r_[H[:3, 3], Rot.from_matrix(H[:3, :3]).as_quat()[[3, 0, 1, 2]]]


def frame(d, k):
    return tf(d.body(k).xpos, d.body(k).xmat)


def make(full=True, split=True, hz=1920, ccd=0, impratio=10.0, encoder=1.0e-6):
    if not split or hz != 1920 or ccd or impratio != 10.0:
        raise ValueError("The portable model has one coupled operating point")
    # For post hoc kinematics full=False also uses the same links and relative frames.
    m = mj.MjModel.from_xml_path(str(CAPTURES / "grasp.xml"))
    for k, v in P["coupling"].items():
        i = m.tendon(k).id
        j = m.equality("rod" + k).id
        m.eq_data[j, 0] = float(v["rod_length_m"]) * 1000.0 - m.tendon_length0[i]
    m.opt.enableflags = int(mj.mjtEnableBit.mjENBL_MULTICCD) if ccd else 0
    m.opt.timestep = 1.0 / hz
    m.opt.impratio = impratio
    k = mj.MjModel.from_xml_path(str(CAPTURES / "observer.xml"))
    k.opt.timestep = m.opt.timestep
    who = mj.mj_name2id(k, mj.mjtObj.mjOBJ_NUMERIC, "encoder_rad")
    if who >= 0:
        k.numeric_data[k.numeric_adr[who]] = encoder
    elif encoder != 1.0e-6:
        raise RuntimeError("encoder override requires actual parameter")
    for ix in range(m.ngeom):
        name = m.geom(ix).name
        family = (
            (2, 4)
            if name.startswith(("f1", "f2", "f3"))
            else (
                (4, 2)
                if name in {"seat", "end", "thread_bound", "nut_bound"} or name.startswith(("m3_grip_", "back_", "rear_collar_"))
                else {"sole": (16, 8), "table": (8, 16)}.get(
                    name, (1, 0) if name.startswith("wall") else (0, 2) if name.startswith("guard_plate_") else (0, 1)
                )
            )
        )
        assert tuple([m.geom_contype[ix], m.geom_conaffinity[ix]]) == family, (name, family)
    assert m.nv == 29 and m.neq == 4 and m.nsensordata == 6
    return m, k


def nominal():
    return np.array(
        [-0.22923614, 0.42150810, -0.22645395, -1.06659407, 0.09235637, 1.66268888, 2.71363250]
    )


def state(m, q=None, ref=0, physical=None, table=200.0, socket=None):
    d = mj.MjData(m)
    d.qpos[:7] = nominal() if q is None else q
    d.ctrl[:7] = d.qpos[:7]
    row = P["reference"][ref]
    for j, u in row["all_q"].items():
        d.joint(j).qpos[0] = u
    d.ctrl[7:] = row.get("motor", row["active"])
    if physical is not None:
        d.joint("payload").qpos[:] = position(physical)
    if socket is not None:
        a = position(socket)
        d.mocap_pos[0] = a[:3]
        d.mocap_quat[0] = a[3:]
    d.mocap_pos[1, 2] = table
    mj.mj_forward(m, d)
    return d


LIFT = np.array(VIEWS["fixed"][0]["q"])
U64 = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
F64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")

HEAD = "max_overlap_um max_digit offregion arm_torque palm_torque finger_torque arm_vel rod_um gap_s miss_s table peak_wrist initial_fz tail_z sd_z tail_xy socket peak_slide warnings off_ticks saturation unexpected floor tail steps n1 n2 n3 last1 last2 last3".split()

MOVE = (
    HEAD
    + " margin_deg track_rad stable_frames max_gap planned_speed line_torque last_j6 samples max_total_nm table_after min_height".split()
)


class Terminate(Exception):
    pass


@cache
def native():
    lib = c.CDLL(str(compile_unit("prefix")))
    lib.transfer.restype = c.c_int
    lib.transfer.argtypes = [c.c_void_p] * 4 + [F64] * 4 + [c.c_int]
    return lib


@dataclass
class Spec:
    x: float = 520.0
    y: float = -210.0
    phase: float = 0.0
    ring: float = 0.0
    play: float = 0.0
    table: float = 200.0
    tx: float = 0.0
    ty: float = 0.0
    target: tuple = (520.0, -210.0, 200.5)
    socket: np.ndarray = field(default_factory=lambda: tf([550, 185, 271.622998]) @ rot([0, 0, 20]))
    close: int = 1
    limit_speed: float = 0.15
    qr: float = np.pi/1440.
    ur: float = 0.0005
    desired: float = 0.0055
    full: bool = True
    split: bool = True
    hz: int = 1920
    ratio: float = 10.0
    friction: float = 0.45
    key_mu: float = 0.32
    rigid: float = 1.0
    soft: float = 0.996
    ccd: int = 0
    world_force: tuple = (0.0, 0.0, 0.0)
    lead_deg: float = 150.0
    twist: float = 0.0
    damp: float = 0.0
    zero_deg: float = 0.0
    encoder: float = 1e-6
    delay_grip: float = 1.5
    offer: bool = False

    def actual(self):
        t = rot([self.tx, self.ty, 0.0])
        z = self.table + 17.84 * np.linalg.norm(t[2, :2])
        return tf([self.x, self.y, z]) @ t @ flip @ rot([0.0, 0.0, self.phase]) @ flip


@lru_cache(6)
def rig_for(full, split, hz, ccd, ratio, enc):
    return make(full, split, hz, ccd, ratio, enc)


class TrialState:
    """Use only one at a time per process. The MuJoCo model cache is process local."""

    def __init__(self, s, trace=False):
        self.choice = 0
        self.stats = np.zeros(5, dtype=np.uint64)
        self.images = {}
        self.fits = {}
        self.s = s
        self.trace = trace
        self.events = []
        self.traces = []
        self.entry = {}
        self.m, self.mk = m, km = [
            copy.copy(x) for x in rig_for(s.full, s.split, s.hz, s.ccd, s.ratio, s.encoder)
        ]
        self.arm = Arm()
        target = tf(s.target) @ flip
        q0 = np.array(VIEWS["wrist"][0]["q"]) if s.offer else self.arm.ik(LIFT, target)
        if q0 is None:
            raise Terminate("PICK_IK")
        if self.arm.margin(q0) < 1.5:
            raise Terminate("PICK_LIMIT")
        self.start = q0
        self.twin = mj.MjData(km)
        d = state(m, q0, physical=s.actual(), table=s.table, socket=s.socket)
        if s.split:
            d.qpos[28:] = [s.play, np.deg2rad(s.ring - s.phase)]
        self.d = d
        for g in range(m.ngeom):
            if m.geom_contype[g] in [8, 16] or m.geom(g).name.startswith("guard_plate_"):
                continue
            if m.geom_contype[g] in [4, 2]:
                m.geom_friction[g, 0] = s.friction
                m.geom_solimp[g, 0] = s.soft
            else:
                m.geom_friction[g, 0] = s.key_mu
        for i in range(m.ngeom):
            if m.geom(i).name.startswith(("nut_bound","m3_grip_","rear_collar_")):m.geom(i).friction[0]=.45
        for i in range(m.ngeom):
            if m.geom(i).name.startswith(("wall","pilot","key")):
                m.geom_solref[i,0]=.0012
                m.geom_solimp[i,0]=.998
                m.geom_solimp[i,1]=.9999
        m.actuator_gainprm[7:, 0] = 120.0e6 * s.rigid
        m.actuator_biasprm[7:, 1] = -120.0e6 * s.rigid
        from . import harness
        self.wire = harness.state(s)
        mj.mj_forward(m, d)
        self.tuples = [item._address for item in [m, d, km, self.twin]]
        self.last = d.ctrl[:7].copy()

    def relative(self):
        return inv(frame(self.d, "frozen_hand") @ H_B) @ frame(self.d, "instrumented_tool") @ flip

    def move(self, key, q=None, t=None, grip=0, load=(1.0, 1.0), observe=True):
        d = self.d
        s = self.s
        if q is None:
            q = self.last
        if t is None:
            t = max(0.35, 1.875 * np.max(abs(q - self.last)) / s.limit_speed + 0.006)
        if t <= 0.002:
            raise ValueError("duration")
        opts = np.array([t, grip, *load, *q, s.qr, s.ur, s.desired, float(observe)], float)
        nmax = int(t * s.hz + 8) if self.trace else 0
        out = np.zeros(64)
        tr = np.zeros((max(1, nmax), 44))
        tic = time.perf_counter()
        n = native().transfer(*self.tuples, self.wire, opts, out, tr, nmax)
        duration = time.perf_counter() - tic
        if n < 0:
            raise Terminate(key + "_" + str(n))
        if n != len(MOVE):
            raise RuntimeError(n)
        self.last = q.copy()
        mj.mj_kinematics(self.m, d)
        r = self.relative()
        tx, ty, yaw = Rot.from_matrix(r[:3, :3]).as_euler("XYZ", degrees=True)
        pos = frame(d, "instrumented_tool")[:3, 3]
        data = dict(zip(MOVE, out[:n]))
        data.update(
            stage=key,
            end_s=d.time,
            wall=duration,
            world_x=pos[0],
            world_y=pos[1],
            world_z=pos[2],
            x=r[0, 3],
            y=r[1, 3],
            z=r[2, 3],
            tilt=np.hypot(tx, ty),
            yaw=yaw,
            spin=np.degrees(self.wire[8]),
            twist_peak=np.degrees(self.wire[9]),
            driven=np.degrees(self.wire[20]),
        )
        self.events.append(data)
        if self.trace:
            self.traces.append(tr[: int(data["samples"])])
        if observe and key.startswith(("route","lift","weigh","picture","ready","secure")):
            # Persistent unloaded motor gap, measured at the end of a segment.
            raw=tr[:int(data['samples'])][-96:,[10,14,19]]
            if len(raw)==96:
                gaps=d.ctrl[8:11]-np.round(raw[::8]/s.qr)*s.qr
                if (np.max(gaps,axis=0)<=.0015+1.e-9).any():
                    if key=='ready':data['stage']='check_grip'
                    raise Terminate('TRANSPORT_GRIP_LOSS')
        return data

    def lift(self):
        self.move("lift", LIFT, t=6.0)
        return self.move("lift_ready", t=0.35)


@cache
def entry_function():
    f = c.CDLL(str(compile_unit("entry"))).seek_path
    f.restype = c.c_int
    f.argtypes = [c.c_void_p] * 4 + [
        F64,
        F64,
        c.c_char_p,
        np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
        c.c_int,
        F64,
        c.c_char_p,
        c.c_char_p,
        c.c_int,
        F64,
        c.c_int,
        c.c_int,
        U64,
        F64,
    ]
    return f


@cache
def residual():
    return np.fromfile(ROOT / "data/precontact.f32", dtype=np.float32)


def execute(t, estimate, case, trace=None):
    ref = np.ascontiguousarray(estimate[:3], float)
    assert ref.shape == (3, 4) and np.isfinite(ref).all()
    assert np.linalg.norm(estimate[3] - [0.0, 0.0, 0.0, 1.0]) < 1.0e-10
    assert abs(t.s.key_mu - case.mu) <= 1.0e-9
    line = ",".join(map(str, asdict(case).values())).encode()
    info = np.zeros(64)
    buffer = c.create_string_buffer(16000)
    capacity = int(t.s.hz * (case.budget + 0.5)) + 4 if t.trace else 0
    positions = np.zeros((max(1, capacity), 31), dtype=float)
    elbow=np.ascontiguousarray(getattr(t,'elbow',[-1.,-1.]),float)
    assert elbow.shape==(2,)
    code = entry_function()(
        *t.tuples,
        t.wire,
        ref,
        line,
        residual(),
        len(residual()),
        info,
        b"" if trace is None else os.fsencode(trace),
        buffer,
        len(buffer),
        positions,
        capacity,
        t.choice,
        t.stats,
        elbow,
    )
    if code:
        raise RuntimeError("ENTRY_" + buffer.value.decode("utf-8"))
    if t.trace:
        t.entry[case.policy] = positions[: int(info[60])]
    columns = buffer.value.decode().splitlines()
    assert len(columns) == 2
    names, values = [s.split(",") for s in columns]
    assert len(names) == len(set(names)) and len(names) == len(values)
    r = dict(zip(names, [*values[:3], *map(float, values[3:])]))
    r.update({"grip_" + k: v for k, v in zip(HEAD, info)})
    r.update(elbow=elbow.tolist(),kinematic_trials=getattr(t,"path_checks",[]))
    r.update(
        goal=case.goal,
        x=r["initial_x"],
        y=r["initial_y"],
        ez=r["initial_z"] - 3.0,
        tx=r["initial_tx"],
        ty=r["initial_ty"],
        yaw=r["initial_yaw"],
        budget=case.budget,
        travel=case.travel,
    )
    return r
