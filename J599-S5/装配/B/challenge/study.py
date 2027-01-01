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


def schedule(u, delay):
    if delay < -1.5:
        # The return branch uses a signed excursion parameter instead
        # of a delay. Its integral is zero from neutral to maximum roll.
        u=max(0.,min(1.,u));peak=.85
        a,b=(0.,peak) if u<=peak else (peak,1.)
        side=-1. if u<=peak else 1.
        return u+side*(-delay)*np.pi/(2*(b-a))*np.sin(np.pi*(u-a)/(b-a))
    if delay<0.:return min(1.,u)
    r=min(1.,max(0.,(u-delay)*8.+.5))
    return r*r*(3.-2.*r)

def fixed_route(t, estimate, meta, item, command):
    # Each leg can consume a different amount of seventh-axis travel.
    # The two elbow schedules are selected from the observed starting pose
    # before contact. Every accepted schedule passes the full mesh screen.
    timing=[-1.,-1.]
    intervals=[[0.,1.],[0.,1.]]
    trials=[]
    while True:
        report=screen(t,estimate,meta,item,command,timing)
        trials.append(dict(**report,elbow=timing.copy()))
        i=report.pop('leg',None)
        why=report['result']
        if why=='OK' or i is None or not item['redundancy'][i] or why not in (
          'RESERVE_iiwa_link_5_iiwa_link_7','RESERVE_JOINT'):
            break
        lo,hi=intervals[i]
        if timing[i]>=0.:
            if why=='RESERVE_JOINT':hi=timing[i]
            else:lo=timing[i]
        if hi-lo<1./32.:break
        intervals[i]=[lo,hi]
        timing[i]=(lo+hi)/2.
    if i==1 and item['redundancy'][1] and why=='RESERVE_iiwa_link_5_iiwa_link_7':
        # The first leg was feasible. Try zero-net elbow excursions
        # on the other leg. Each is screened at all six heights.
        for swing in (-3.,-2.,-4.):
            timing[1]=swing
            report=screen(t,estimate,meta,item,command,timing)
            trials.append(dict(**report,elbow=timing.copy()))
            report.pop('leg',None)
            if report['result']=='OK':break
    t.elbow=timing
    t.path_checks=trials
    return report

def screen(t, estimate, meta, item, command, timing):
    # Only measured arm angles, estimated workpiece frame, reserved motion and
    # the planned line history enter the route screen. No hidden offset input.
    half = item["arc"]
    line = meta["request"]["line"]
    shift=item['shift']
    need = abs(meta["observations"]["plan_roll_deg"]) + half + 1.0 + shift

    leg=None
    def report(status):
        return dict(
            result=status,leg=leg, angular_need=need, route_width=half, checked=count, minimum_margin=margin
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
            leg=int(sign>0)
            drift=item["redundancy"][leg]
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
                    v[2]=np.radians((theta-previous)*sign)*drift*schedule(.5*(theta+previous)/(cap-1.),timing[leg])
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
    # This is a precondition of this test, not a controller measurement.
    # Loss of grasp can drop the article onto the fixture before registration.
    # Record that outcome without replacing the article or injecting a pose.
    if gap<=0.:
        report=dict(result='CONTACT_BEFORE_APPROACH',observed_gap_mm=float(gap))
    t.choice = GEOM[opt["geometry"]]
    # Snapshot for offline checks. Do not feed this relative pose to the controller.
    initial = (t.d.qpos.copy(), arm.inv(altered) @ d.frame(t.d, "instrumented_tool"))
    return t, E, case, simulate.compatible(report), altered, initial



def symmetric(t,E,meta,item,command):
    # Preserve the full requested sweep. When collision avoidance already
    # needs a large excursion, do not spend the reserve of the shorter leg.
    initial=fixed_route(t,E,meta,item,command)
    plan=[dict(shift=item['shift'],elbow=t.elbow.copy(),**initial)]
    order=(t.elbow.copy(),t.path_checks.copy())
    if initial['result']!='OK' or item['arc']<180. or min(t.elbow)<-1.5:return item['shift'],initial,plan
    lo,hi=-1.,item['shift'];result=initial
    # One degree is the trajectory tracking envelope checked on each leg.
    # Stop refining when another sub-bin decision would compete with it.
    while hi-lo>1.:
        shift=float(np.floor(.5*(lo+hi)))
        request=dict(item,shift=shift)
        candidate=fixed_route(t,E,meta,request,command)
        plan.append(dict(shift=shift,elbow=t.elbow.copy(),**candidate))
        if candidate['result']=='OK'and min(t.elbow)>=-1.:
            order=(t.elbow.copy(),t.path_checks.copy());result=candidate;hi=shift
        else:lo=shift
    t.elbow,t.path_checks=order
    return hi,result,plan

def check_path(t,estimate,meta,item,command):
    shift,reply,tests=symmetric(t,estimate,meta,item,command)
    t.roll_shift=shift
    t.path_checks.append(dict(selected=shift,elbow=t.elbow.copy(),ledger=tests))
    return reply
