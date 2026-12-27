"""错键与偏心对照。只在已验证的观察、抓取和搬运检查点上引入未知的静态配合差异。"""

import tempfile
from dataclasses import make_dataclass
from profiles import CONTROL, PLANT
from pathlib import Path

import numpy as np
import mujoco as mj
from branch import ready as r
from branch.ready import read, require, save, sha
from twin import arm, simulate
from twin import dynamics as d
from twin.build import compile_unit
from twin.data import HOME
from twin.design import Case


# Extra values are encoded after the base cable and pickup fields.
Input=make_dataclass("Input",
    [(name,float,default) for name,default in
     {"image_x":0., "image_y":0., **CONTROL, **PLANT}.items()],
    bases=(Case,), namespace={"__module__":__name__})


GEOM = {"native": 0, "fast": 1}


def check_path(t, estimate, meta, item, command):
    # Only measured arm angles, estimated workpiece frame, reserved motion and
    # the planned line history enter the route screen. No hidden offset input.
    half = item["arc"]
    line = meta["request"]["line"]
    shift=item['shift']
    need = abs(meta["observations"]["plan_roll_deg"]) + half + 1.0 + shift

    def report(status):
        return dict(
            result=status, angular_need=need, route_width=half, checked=count, minimum_margin=margin
        )

    q = np.rint(t.d.qpos[:7] / t.s.encoder) * t.s.encoder
    robot = arm.Arm()
    count = 0
    margin = robot.margin(q)
    if line and (half < shift+.5 or need > item["cable_turn_deg"] + 1.e-10):
        return report("CABLE_LIMIT")
    scene = arm.Scene(robot)
    within = arm.inv(arm.H_B) @ estimate
    start = robot.fk(q) @ within
    # Extra pre-contact lateral motion is considered in the estimated frame only.
    # This is a discrete reachability screen. It does not certify every trajectory.
    dx, dy = command
    if dx or dy:
        for theta in (0.0, -half):
            current = q
            for a in np.linspace(0.0, 1.0, 9):
                cmd = (
                    start
                    @ arm.tf([a * dx, a * dy, -1.6])
                    @ arm.rot([0.0, 0.0, theta])
                    @ arm.inv(within)
                )
                w = robot.ik(current, cmd)
                if w is None:
                    return report("RESERVE_IK")
                margin = min(margin, robot.margin(w))
                if margin < 0.50:
                    return report("RESERVE_JOINT")
                hit, n = scene.verify(arm.grid(current, w, 0.004), docking=True)
                count += n
                if hit:
                    return report("RESERVE_" + hit)
                current = w
        start = start @ arm.tf([dx, dy, 0.0])
    for h in [0.0, -3.8, -5.1] + ([-7.0, -9.0, -9.6] if item["goal"] == 6.0 else []):
        for sign in (-1.0, 1.0):
            current = q
            # Arm path on the nominal docking axis. The screened path uses
            # the same joint-3 null-space bias as the measured velocity servo.
            drift=item['redundancy'][int(sign>0)]
            cap=half+sign*shift+1.
            for theta in np.minimum(np.arange(0.,cap+.4999999,.5),cap):
                cmd = (
                    start @ arm.tf([0.0, 0.0, h]) @ arm.rot([0.0, 0.0, sign * theta]) @ arm.inv(within)
                )
                guess=current
                if theta and drift:
                    f=robot.fk(current)
                    mj.mj_comPos(robot.m,robot.d)
                    j=robot.J
                    mj.mj_jac(robot.m,robot.d,j[:3],j[3:],f[:3,3],robot.tool)
                    j[3:]*=50.
                    v=np.zeros(7)
                    v[2]=np.radians((theta-previous)*sign)*drift
                    guess=current+(v-j.T@np.linalg.solve(j@j.T+np.eye(6)*.25,j@v))
                previous=theta
                w = robot.ik(guess, cmd, damp=.5 if drift else 1.)
                if w is None:
                    return report("RESERVE_IK")
                margin = min(margin, robot.margin(w))
                if margin < 0.50:
                    return report("RESERVE_JOINT")
                hit, n = scene.verify(arm.grid(current, w, 0.004), docking=True)
                count += n
                if hit:
                    return report("RESERVE_" + hit)
                current = w
    return report("OK")


def residual(opt):
    return arm.tf([opt["dx"], opt["dy"], 0.0]) @ arm.rot([0.0, 0.0, opt["slot_deg"]])


def start(prefix, meta, item, opt, command=(0.0, 0.0)):
    t, E = r.restore(prefix)
    case = r.request(t, meta, item)
    report = check_path(t, E, meta, item, command)
    require(
        case.x == case.y == case.ez == case.tx == case.ty == case.yaw == 0.0, "不允许提供真实初始偏差"
    )
    # Physical geometry was set before pickup. There is no angle injection here.
    altered = t.s.socket
    require(np.array_equal(residual(opt), np.eye(4)), "接近后改动了装配姿态")
    gap = (d.frame(t.d, "instrumented_tool")[:3, 3] - altered[:3, 3]) @ altered[:3, 2]
    require(gap > 2.0, "诊断必须从接触前开始")
    t.choice = GEOM[opt["geometry"]]
    # Snapshot for offline checks. Do not feed this relative pose to the controller.
    initial = (t.d.qpos.copy(), arm.inv(altered) @ d.frame(t.d, "instrumented_tool"))
    return t, E, case, simulate.compatible(report), altered, initial


