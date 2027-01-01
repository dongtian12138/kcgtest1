"""Initial draws are independent of the online policy. Values in a Case configure a simulated instrument."""

from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .dynamics import Spec
from .rays import pose
from .route import CENTER

SEED = 431895


@dataclass
class Case:
    id: str
    policy: str = "arc"
    seed: int = 904
    x: float = 0.1
    y: float = -0.15
    ez: float = 0.2
    tx: float = 0.15
    ty: float = -0.15
    yaw: float = 1.5
    mu: float = 0.32
    noise: float = 0.8
    white: float = 0.03
    drift: float = 0.005
    cable: float = 0.0
    drag: float = 0.0
    delay: float = 0.006
    quant: float = 0.05
    tq: float = 0.05
    span: float = 5.0
    travel: float = 15.0
    yaw_speed: float = 0.4
    goal: float = 2.1
    budget: float = 75.0
    log: int = 0
    drift_amp: float = 0.0
    flex: float = 0.0
    torque_bias: float = 0.0
    offset_sensor: float = 3.0
    cadence: float = 1.0 / 240.0
    tdelay: float = 0.004
    txbias: float = 0.0
    tybias: float = 0.0
    tzbias: float = 0.0
    com: float = 13.0
    twist_bias: float = 0.0
    average: int = 1
    axial_k: float = 0.0
    axial_bias: float = 0.0
    roll_damping: float = 0.0
    ft_force_res: float = 0.01
    ft_torque_res: float = 0.1


def disk(r, rng):
    a = rng.uniform(0, 2 * np.pi)
    return r * np.sqrt(rng.random()) * np.array([np.cos(a), np.sin(a)])


def scene(i, slot, seed):
    rng = np.random.default_rng([seed, 1 + int(slot), i])
    dr = disk(2.0 if slot else 0.60, rng)
    dz = rng.uniform(-0.70, 0.70) if slot else rng.uniform(-0.5, 0.5)
    tilt = disk(0.65, rng)
    ang = rng.uniform(-180.0, 180.0)
    return np.r_[dr, dz, tilt, ang], rng.uniform(-180.0, 180.0)


def param(T):
    return np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_euler("XYZ", degrees=True)]


def make(v):
    return pose(v[:3], v[3:])


def sample(i, indexed, seed):
    gp, ring = scene(i, False, seed)
    sw, _ = scene(i, True, seed)
    stream = np.random.default_rng([seed, i, 994])
    tray = stream.uniform(-12.0, 12.0)
    sw[5] = stream.uniform(16.0, 24.0)
    if indexed:
        gp[5] = tray
    return gp, sw, ring


def disturbances(n, seed, tier="working", x_range=None, yaw_range=None, iid=False):
    a = (
        np.random.default_rng(seed).random((n, 14))
        if iid
        else qmc.LatinHypercube(14, seed=seed).random(n)
    )
    p = {
        "easy": (0.22, 0.15, 0.10, 2.0, 0.003, 0, 0.005, 0.002, 0.025, 0.5),
        "working": (0.60, 0.55, 0.25, 4.0, 0.007, 8.0, 0.020, 0.005, 0.05, 1.0),
        "tether": (0.60, 0.55, 0.25, 4.0, 0.007, 35.0, 0.065, 0.005, 0.05, 1.0),
        "hard": (1.00, 1.10, 0.45, 9.0, 0.018, 65.0, 0.12, 0.020, 0.10, 2.0),
    }[tier]
    rmax, tilt, ez, yaw, drift, cable, drag, quant, white, level = p
    if x_range is not None:
        rmax = x_range
    if yaw_range is not None:
        yaw = yaw_range
    for i, v in enumerate(a):
        r = rmax * np.sqrt(v[0])
        th = 2 * np.pi * v[1]
        t = tilt * np.sqrt(v[2])
        psi = 2 * np.pi * v[3]
        yield dict(
            seed=seed * 10000 + i,
            x=r * np.cos(th),
            y=r * np.sin(th),
            tx=t * np.cos(psi),
            ty=t * np.sin(psi),
            yaw=yaw * (2 * v[4] - 1),
            ez=ez * (2 * v[5] - 1),
            mu=0.15 + 0.4 * v[6],
            noise=level * (0.5 + 0.5 * v[7]),
            drift=drift * (0.3 + 0.7 * v[8]),
            cable=cable * v[9],
            drag=drag * v[10],
            delay=0.012 * v[11],
            quant=quant,
            tq=0.005,
            white=white * v[12],
        )


@cache
def disturb(seed):
    # Fixed vector protects pairing when pilot and test subsets differ in size.
    return list(disturbances(2048, seed, "tether", iid=True))


def inputs(seed, i, *, line=False, free=False, scale=1.0, angle_bias=0.0, **kw):
    delta = disturb(seed)[i]
    a = np.random.default_rng([seed, i, 137])
    pos = a.uniform(-16.0, 16.0, 2)
    part, socket, ring = sample(i, not free, seed)
    slot = CENTER @ make(socket)
    tilt = a.uniform(-0.28, 0.28, 2)
    az = a.uniform(0.0, 2.0 * np.pi)
    f = scale * delta["drag"]
    distance=max(0.,abs((ring-part[-1]+37.641683508261+45.)%90.-45.)-0.4493786628477045)
    blend=3.0
    loss=.5*distance*distance/blend if 0.<blend and distance<blend else distance-.5*blend
    intrusion=max(0.,0.25-0.09999999999999996*loss)
    params = dict(
        x=520.0 + pos[0],
        y=-210.0 + pos[1],
        phase=part[-1],
        ring=ring,
        play=a.uniform(-0.525+intrusion, 0.525),
        table=200.0 + a.uniform(-0.08, 0.08),
        tx=tilt[0],
        ty=tilt[1],
        socket=slot,
        friction=a.uniform(0.18, 0.55),
        key_mu=delta["mu"],
        rigid=a.uniform(0.8, 1.2),
    )
    if line:
        params.update(
            world_force=(f * np.cos(az), f * np.sin(az), a.uniform(-0.08, 0.02) * scale),
            twist=float(delta["cable"] * scale),
            damp=0.8 * scale,
            zero_deg=angle_bias,
        )
    return Spec(**dict(params, **kw))


def controller(i, seed, s, policy, *, trace=False, **kw):
    z = disturb(seed)[i]
    # Plant and sensory noise are independent of the command generator; no initial
    # misalignment, answer, or simulated grip condition is passed to the latter.
    d = dict(
        id="assembly_%04d" % i,
        seed=z["seed"],
        policy=policy,
        x=0.0,
        y=0.0,
        ez=0.0,
        tx=0.0,
        ty=0.0,
        yaw=0.0,
        mu=s.key_mu,
        noise=z["noise"],
        white=z["white"],
        drift=z["drift"],
        delay=z["delay"],
        quant=0.05,
        tq=0.05,
        log=int(trace),
    )
    return Case(**dict(d, **kw))
