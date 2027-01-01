"""The task designer, not a callable estimator. All phase draws are private to the simulated scene.
The active solver uses only axis fits, a neutral arm transport and measured feedback.
"""

from functools import cache
import numpy as np

from .arm import tf, inv, rot, B_W, H_B
from .data import plan as VIEWS
from .dynamics import LIFT, frame, Terminate
from .camera import image, shadow, occluder
from .route import Plan, CENTER, plan_observation
from . import rays
from .sensor import blocks, sensor
from .estimate import fit_rim, Reject


def layout(s, i, mode):
    """Place real model bodies before even the first exposure. No change at handoff."""
    # Use separate random streams for both orientations, with their own namespace.
    # Deliberately independent of noises, tray pose, arm and cable.
    part = np.random.default_rng([0xD291043, i, 123]).uniform(-180.0, 180.0)
    slot = np.random.default_rng([0xD291043, i, 987]).uniform(-180.0, 180.0)
    family = mode.split("_")[1]
    if family in ("local", "edge") or family.startswith("set"):
        if family.startswith("set"):
            offset = float(family[3:])
            if not -180.0 <= offset <= 180.0:
                raise ValueError("未支持的安装角")
        else:
            width = {"local": 8.0, "edge": 39.0}[family]
            offset = np.random.default_rng([0xD291043, i, 456]).uniform(-width, width)
        slot = (offset - part + 180.0) % 360.0 - 180.0
    elif family != "uniform":
        raise ValueError("未支持的供料组")
    x, z = s.socket[:3, 3].copy(), s.socket[:3, 2].copy()
    # Recover the tilt with the independent last XYZ rotation removed.
    a = np.arctan2(-z[1], z[2])
    b = np.arcsin(z[0])
    s.socket = (
        tf(x) @ rot([np.degrees(a), 0.0, 0.0]) @ rot([0.0, np.degrees(b), 0.0]) @ rot([0.0, 0.0, slot])
    )
    assert np.allclose(s.socket[:3, 2], z, atol=1.0e-12, rtol=0.0)
    s.phase = float(part)
    # In the dressed group a physical guide keeps the bend in the finger gap
    # at pickup. A +/-5 degree setup tolerance, not a known keyed pose.
    # This specifies the unstressed bend at the termination. All distal
    # segment frames evolve independently under load.
    if "_dress" in mode:
        scatter = np.random.default_rng([0xD291043, i, 389]).uniform(-5.0, 5.0)
        s.lead_deg = float(150.0 - part + scatter)
    # These interventions are set before pickup, never at entry.


@cache
def planner():
    # Start at actual LIFT. No excursion for an end-face picture and no
    # dependence on any G*-view pose, flange orientation or socket clocking.
    return Plan(LIFT)


def rim(z, dirs, T):
    ok = np.isfinite(z) & (z > 20.0) & (z < 1.0e4)
    p = (dirs[ok] @ T[:3, :3].T) * z[ok, None] + T[:3, 3]
    center, R, residual, radius = fit_rim(p, True)
    n = R[:, 2]
    tx, ty = np.degrees([np.arctan2(-n[1], n[2]), np.arcsin(n[0])])
    return dict(
        center=center.tolist(),
        tilt=[float(tx), float(ty)],
        residual=float(residual),
        radius=float(radius),
    )


def survey(t, i, seed, condition):
    """Only a plane normal and the center of an annulus pass into motion planning."""
    for j, row in enumerate(VIEWS["wrist"]):
        if j:
            t.move("observe" + str(j), np.array(row["q"]), load=(0.0, 0.0), observe=False)
        t.move("focus" + str(j), t=0.45, load=(0.0, 0.0), observe=False)
        q = np.rint(t.d.qpos[:7] / t.s.encoder) * t.s.encoder
        view = t.arm.fk(q) @ B_W
        optical = frame(t.d, "frozen_hand") @ H_B @ B_W
        fr = object.__new__(rays.Frame)
        fr.tile = rays.Tile(inv(CENTER) @ view, 29)
        fr.static = np.minimum(shadow(fr.tile, optical, t.d, True),occluder(t.wire).depth(fr.tile,optical))
        clean = rays.usd("socket").depth(fr.tile, inv(t.s.socket) @ optical)
        depth = np.minimum(clean, fr.static)
        z, r, c = sensor(depth, fr, blocks[condition], seed, i, j, True, condition == "rough")
        image(t, "socket" + str(j), z, r, c)
        try:
            fit = rim(z, r, c)
        except Reject:
            continue
        t.fits["socket"] = dict(views=j + 1, **fit)
        return t.fits["socket"]
    raise Terminate("WRIST")


def plan(w):
    # Lateral and axial components at 0.25 mm, tilts at 0.5 deg.
    # Each 6th element is fixed to the neutral hand convention by design.
    nominal = np.array([0.0, 0.0, 0.5, 0.0, 0.0, 0.0])
    axis = np.array([*w["center"], *w["tilt"], 0.0])
    return plan_observation(nominal, axis, 1, planner(), 0.25, 0.50)
