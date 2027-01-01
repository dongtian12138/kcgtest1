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
    if len(q)==15:
        from .kcg import expand
        d.qpos[:21]=expand(q)
    else:
        d.qpos[: len(q)] = q
    mj.mj_kinematics(m, d)
    return d


def encode(x, arm=0.00005, digit=0.001):
    from .kcg import encode_hand
    return np.r_[arm * np.rint(x[:7] / arm),encode_hand(x)]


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

    def draw(self, parts, cable=True, debug=False, material=None):
        tile = self.tile
        v = np.broadcast_to(np.inf, tile.shape)
        if parts is not None:
            b, n = parts
            u = rays.usd("body").depth(tile, inv(b) @ G) if b is not None else v
            w = rays.usd("nut").depth(tile, inv(n) @ G) if n is not None else v
            z = o.occluder(material).depth(tile, G) if cable and b is not None else v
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


def shell(p,fan=False,*,local_check=True):
    if not np.isfinite(p).all() or len(p) < 160:
        return dict(status="NO_SHELL", n=len(p))
    r = np.linalg.norm(p[:, :2], axis=1)
    if fan:
        # Fit the stationary OD first. The centre of the back of the insert
        # is under the conductors. Only measure exposed outer rim metal.
        side=p[(r>=16.)&(r<=20.8)&(p[:,2]>22.75)&(p[:,2]<26.25),:2]
        center=fit(side,18.4)
        if not center or center["constraint"]<.04:return dict(status="NO_SIDE")
        rr=np.linalg.norm(p[:,:2]-[center['x'],center['y']],axis=1)
        band=p[(rr>15.3)&(rr<17.5)&(p[:,2]>27.)&(p[:,2]<33.),2]
    else:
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
    if a["sectors"] < 4 or a["constraint"] < 0.04 or a["inliers"] < 45 or (local_check and a["lateral"] > 1.5):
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


def retained(a, b, lift, estimates, deflection, delta):
    """Two views of the same body. Compare its mating end in the hand
    frame and the residual closure at the rear gripping section separately.
    Only the two pre-existing images, FK and finger readbacks are used.
    """
    if not 6.5 <= lift <= 9.5:
        return dict(reason="PROOF_TRAVEL")
    for label,obs in zip(("A_","B_"),(a,b)):
        if obs["status"]!="SEEN":
            return dict(reason=label+obs["status"])
    if not all(estimates):
        if max(a["lateral"],b["lateral"])>1.5:
            return dict(reason="NO_AXIS")
        return judge(a,b,lift)
    point=np.array([x['point'] for x in estimates])
    axis=np.array([x['normal'] for x in estimates])
    if not np.isfinite(point).all() or not np.isfinite(axis).all():
        return dict(reason="NO_AXIS")
    # K compared the centre at z approximately 24.5 mm with the front
    # capture radius. Tilt alone then masquerades as translation.
    dz=float(point[1,2]-point[0,2])
    dr=float(np.linalg.norm(np.diff(point[:,:2],axis=0)))
    face=float(np.linalg.norm(point[:,:2],axis=1).max())
    rear=point+29.*axis
    shift=float(np.linalg.norm(np.diff(rear[:,:2],axis=0)))
    # The nominal proximal drive Jacobian is about 0.19 m at the tip.
    # Use its lower 0.16 m working scale and subtract the full measured
    # Hall change and one position count before declaring radial reserve.
    slack=160.*(float(np.min(deflection))-delta-np.pi/1440.)-shift
    # Use both rigid face and exposed back-metal lift. A tilted circle
    # seen through a partial arc need not have an invariant median height.
    observed=lift+dz
    rim=lift+b["z"]-a["z"]
    ok=face<=1.5 and dr<=.35 and slack>0. and 6.5<=observed<=9.5 and 6.5<=rim<=9.5
    return dict(reason="CONSISTENT" if ok else "DRIFT",dz=dz,dr=dr,
                face_mm=face,rear_motion_mm=shift,reserve_mm=slack,
                front_travel_mm=observed,rim_travel_mm=rim)


D = [8, 10, 13]


def capture(t, q, i, j, wire, condition):
    # Only the renderer can see the full state. Window.center and q in the
    # returned packet use rounded arm and finger readings, not object poses.
    x = Window(q)
    z = x.draw(payload(q), wire, material=t.wire)
    image = x.capture(z, i, j, condition)
    o.image(t, "proof" + str(j), *image[:3])
    return x.center.copy(), image


def confirmed(a, b, reference, demand=None):
    q0, q1 = a[1][-1][D], b[1][-1][D]
    deflection = reference - q1
    delta = np.max(abs(q1 - q0))
    enc = bool(
        np.min(deflection) >= (0.002 if demand is None else demand-.003)
        and np.max(deflection) <= (0.009 if demand is None else demand+.003)
        and delta <= 0.0031
        and np.min(q1 - HOME) >= 0.034
        and np.max(q1 - HOME) <= 0.061
    )
    from .registration import register
    def hand_surface(tile,calib,arm):
        return o.mask(tile,calib,o.hand_links(arm))
    frames,offset=register([a[1],b[1]],fk,hand_surface)
    from .inhand import estimate
    observed=estimate(frames)[2]
    s0,s1=[shell(read(*x),demand is not None) for x in frames]
    distance = np.linalg.norm(b[0] - a[0])
    legacy = judge(s0,s1,distance)
    pair=[shell(read(*x),demand is not None,local_check=False) for x in frames]
    v = retained(*pair,distance,observed,deflection,delta)
    return dict(
        measured_axis=observed,
        proof_common_mm=offset.tolist() if offset is not None else None,
        proof_optical=v["reason"],
        proof_retention=v,proof_legacy=legacy,
        proof_encoder=enc,
        proof_dq=delta,
        proof_min=float(np.min(deflection)),
        proof_max=float(np.max(deflection)),
        proof_hand=distance,
        proof_dz=v.get("dz"),
        proof_dr=v.get("dr"),
        proof_seen=bool(v["reason"] == "CONSISTENT"),
    )

def above_socket(t, i, j, condition):
    # A standard global-camera exposure, with socket, wires, hand and
    # carried body in the z-buffer. The controller gets no object mask.
    q=t.d.qpos.copy()
    x=Window(q)
    socket=rays.usd('socket').depth(x.tile, inv(t.s.socket)@G)
    z=np.minimum(x.draw(payload(q),True,material=t.wire),socket)
    data=x.capture(z,i,j+2,condition)
    o.image(t,'hover'+str(j),*data[:3])
    return data

def approaching(t,i,j,condition):
    """Open-finger snapshot after approach. Same lens bias as the lift images."""
    q=t.d.qpos.copy()
    x=Window(q)
    data=x.capture(x.draw(payload(q),True,material=t.wire),i,8+j,condition)
    o.image(t,'before'+str(j),*data[:3])
    return data

def shell_center(images):
    from .registration import register
    def hand(tile,calib,d):return o.mask(tile,calib,o.hand_links(d))
    frames,offset=register(images,fk,hand)
    if offset is None:return None
    xyz=np.concatenate([read(*f)for f in frames])
    # A radial fit on the end ferrule, clear of the coupling nut and
    # exposed conductors. No mark or circumferential correlation is used.
    a=xyz[:,:2]
    v=a[(xyz[:,2]>23.)&(xyz[:,2]<25.8)&(np.linalg.norm(a,axis=1)>10.)]
    if len(v)<60:return None
    u=np.zeros(2)
    for spread in [3.,1.5,1.,.6,.4,.3,.3]:
        dv=v-u;r=np.linalg.norm(dv,axis=1)
        e=r-18.25;A=dv/r[:,None]
        weights=1./(1.+(e/spread)**2)
        M=(A.T*weights)@A
        if np.linalg.eigvalsh(M)[0]<.06*weights.sum():return None
        u+=np.linalg.solve(M,(A.T*weights)@e)
    if np.linalg.norm(u)>25.-18.25 or np.median(abs(e))>.60:return None
    return dict(center=u.tolist(),pixels=len(v),residual_mm=np.median(abs(e)),
                registration_mm=offset.tolist())

def fixture_snapshot(t,i,condition):
    """A second region of the fixed camera at the tray observation time.
    Everything above the workcell plate (z=200 mm) is depth-buffered.
    Only pixels, nominal calibration and rays leave the sensor."""
    from .route import CENTER
    x=object.__new__(View)
    x.q=encode(t.d.qpos)
    x.tile=tile=rays.Tile(inv(CENTER)@G,30)
    tile.T=G
    plate=(200.-G[2,3])/(tile.dirs@G[2,:3])
    x.cover=np.minimum(shadow(tile,G,t.d,False),plate)
    socket=rays.usd('socket').depth(tile,inv(t.s.socket)@G)
    depth=np.minimum(socket,x.draw(payload(t.d.qpos),True,material=t.wire))
    data=x.capture(depth,i,10,condition)
    o.image(t,'fixture',*data[:3])
    return data[:3]
