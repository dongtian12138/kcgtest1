"""Active task, from the first independent wrist exposure to a live grasped checkpoint.
Only the first function defines the environment. The next stages consume delivered observations."""

import mujoco as mj
import numpy as np

from .arm import flip, grid, inv, tf
from .camera import tray_view
from .pair import layout, planner, survey, plan
from .design import SEED, inputs, param
from .dynamics import LIFT, Terminate, TrialState
from .proof import capture, confirmed


def pickup_ik(t, xyz):
    q = t.arm.ik(LIFT, tf(xyz) @ flip)
    if q is None:
        raise Terminate("PICK_IK")
    if t.arm.margin(q) < 1.5:
        raise Terminate("PICK_LIMIT")
    return q


def fly(t, target, routed=True):
    t.s.target = tuple(target)
    t.start = pickup_ik(t, target)
    # Go around the expected swept volume of the plug-end bend.
    route = {}
    if routed:
        route["around"] = pickup_ik(t, target + [-160.0, -70.0, 88.0])
    route["above"] = pickup_ik(t, target + [0.0, 0.0, 64.0])
    route["down"] = t.start
    prev = t.last
    for k, q in route.items():
        poses = grid(prev, q, 0.01)
        hit, n = planner().scene.verify(poses, plug=False)
        if hit:
            raise Terminate("APPROACH_" + hit)
        prev = q
    for k, q in route.items():
        t.move(k, q, t=6.5 if k == "down" else None, load=(0.0, 0.0), observe=False)
    # The cable is assumed supported before the simulated proof lift.
    t.wire[5] = t.d.time + 0.25 + t.s.delay_grip


def initial_path(t):
    # Geometric screen using the estimated grasp and existing arm margin.
    scene = planner().scene
    for a, b in [(t.start, t.z8), (t.z8, LIFT)]:
        # Pickup intentionally starts at the support plane. Keep the robot
        # checks, apply a tray-specific bound in place of the 9 mm
        # free-transport margin until the part has cleared the support.
        poses = grid(a, b, 0.010)
        hit, count = scene.verify(poses, docking=True, plug=False)
        if hit:
            return hit
        for q in poses:
            body = t.arm.fk(q)
            if body[2, 3] - 24.5 * np.linalg.norm(body[2, :2]) < 198.0:
                return "UNDER_TRAY"
            if np.linalg.norm(body[:2, 3] - [550.0, 185.0]) < 110.0:
                return "RECEPTACLE"
    return ""


def trial(i, mode, cell):
    # The only initial-condition interventions occur here, outside the controller.
    wire = True
    spec = {"settings": dict(full=True, encoder=0.00005, close=2)}
    s = inputs(SEED, i, line=wire, free=False, **spec["settings"])
    layout(s, i, mode)
    s.offer = True
    t = TrialState(s, trace=True)
    # The ring proxy collides only with fingers. All thread, pawl and
    # thrust forces are generated independently of these two inputs.
    # MuJoCo combines the default sliding coefficients by taking the larger.
    t.m.geom("nut_bound").friction[0] = cell['ring_grip_mu']
    cap = cell['finger_cap_nm'] * 1.e6
    t.m.actuator_forcerange[8:11] = [-cap, cap]
    if mode.startswith("zero"):
        for model in [t.m, t.mk]:
            model.opt.gravity[:] = 0.0
    t.d.qacc_warmstart[:] = 0.0
    mj.mj_forward(t.m, t.d)
    return t, wire


def evidence(t, i, wire, r, condition, cable_turn_deg):
    s = t.s
    r["line"] = wire
    w = survey(t, i, SEED, condition)
    r["axis"] = w
    pickup, r["center"] = tray_view(t, SEED, i, condition, wire)
    if pickup is None:
        raise Terminate("PICK_VIEW")
    target = np.round(pickup / 0.25) * 0.25 + [0.0, 0.0, 0.5]
    r["target"] = target.tolist()
    fly(t, target, True)
    t.move("tare", t=0.25, load=(0.0, 0.0), observe=False)
    clamp = t.move("grip", t=s.delay_grip, grip=s.close, load=(0.0, 0.0), observe=False)
    r["closure"] = int(clamp["stable_frames"])
    if r["closure"] < 24:
        raise Terminate("INCOMPLETE_CLOSURE")
    t.z8 = t.arm.ik(t.start, tf([0, 0, 8]) @ tf(s.target) @ flip)
    if t.z8 is None:
        raise Terminate("NO_PROOF_IK")
    unsafe = initial_path(t)
    if unsafe:
        raise Terminate("FIRST_" + unsafe)
    photo1 = capture(t, t.d.qpos.copy(), i, 0, wire, condition)
    t.move("proof", t.z8, t=1.8, load=(0.0, 1.0))
    t.move("weigh", t=0.30)
    photo2 = capture(t, t.d.qpos.copy(), i, 1, wire, condition)
    test = confirmed(photo1, photo2, t.d.ctrl[[8, 9, 10]].copy())
    # Continue the physical hold during the nominal image-processing latency.
    t.move("picture_proof", t=0.20)
    r.update(test)
    if not test["proof_encoder"]:
        raise Terminate("FINGER")
    if not test["proof_seen"]:
        raise Terminate("LIFT_" + test["proof_optical"])
    t.lift()
    sol, est = plan(w)
    if sol["status"] != "OK":
        raise Terminate(str(sol["status"]))
    r.update(roll=sol["twist_end"], peak=sol["twist_peak"], plan_margin=sol["margin_deg"])
    if wire and sol["twist_peak"] > cable_turn_deg:
        raise Terminate("CABLE_LIMIT")
    mark = t.relative()
    for j, q in enumerate(sol["path"][1:]):
        t.move("route" + str(j), q)
    t.move("ready", t=0.5)
    # Retrospective only. Neither value is available to the controller.
    delta = param(inv(mark) @ t.relative())
    r.update(slip_mm=np.linalg.norm(delta[:3]), slip_deg=np.linalg.norm(delta[3:]), slip_yaw=delta[5])
    r["observer_transform"] = est.tolist()
    return est
