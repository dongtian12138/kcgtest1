"""Active task, from the first independent wrist exposure to a live grasped checkpoint.
Only the first function defines the environment. The next stages consume delivered observations."""

import os
import mujoco as mj
import numpy as np

from .arm import flip, grid, inv, tf, rot
from .camera import tray_view
from .pair import layout, planner, survey, plan
from .design import SEED, inputs, param
from .dynamics import LIFT, Terminate, TrialState
from .proof import capture, confirmed


def pickup_ik(t, xyz, heading=0.):
    goal=tf(xyz)@rot([0.,0.,heading])@flip if heading else tf(xyz)@flip
    q = t.arm.ik(LIFT, goal)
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

def refine_grip(t,i,condition,r,dt0):
    from .proof import approaching,shell_center
    frames=[]
    for j in range(2):
        t.move('capture'+str(j),t=.15,load=(0.,0.),observe=False)
        frames.append(approaching(t,i,j,condition))
    obs=shell_center(frames)
    r['open_hand']=obs
    if obs is not None:
        # Motion of the part on the tray while the open hand approached.
        # Predict only to closure, with the measured elapsed sensing time.
        gap=np.array(obs["center"])
        duration=max(1.,np.sqrt(6.*np.linalg.norm(gap)/20.))
        horizon=duration+.25+.095+.035/.09
        gap*=1.+min(1.,horizon/(t.d.time-dt0))
        target=np.array(t.s.target)+np.r_[gap,0.]
        # Both tray views are unchanged. The additional turn is made
        # with the hand open, about the already measured centre.
        heading=getattr(t,"pick_heading",0.)
        q=pickup_ik(t,target,heading)
        if heading:r["grasp_heading_deg"]=heading
        hit,n=planner().scene.verify(grid(t.last,q,.005),plug=False)
        if hit:raise Terminate("APPROACH_"+hit)
        t.move("capture_offset",q,t=duration,load=(0.,0.),observe=False)
        t.s.target=tuple(target)
        t.start=q
        r["target"]=target.tolist()
    # Same release of the existing launch restraint relative to the grasp.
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
    s.world_force=(0.,0.,0.);s.twist=0.;s.damp=0.
    s.offer = True
    if os.getenv("F_POLICY","F")!="E":
        # The cable is already loaded before the proof lift. Request the
        # derived holding margin at the first closure, not after trial lift.
        s.close=3
        s.desired=transport_gap()
        s.delay_grip=1.90
    t = TrialState(s, trace=True)
    # The change of direction of a known transverse lead is greatest
    # when the requested excursion includes the opposite half-plane.
    t.opposed=max(0.,-np.cos(np.radians(min(180.,cell['half_arc_deg']))))
    # The ring proxy collides only with fingers. All thread, pawl and
    # thrust forces are generated independently of these two inputs.
    # MuJoCo combines the default sliding coefficients by taking the larger.
    for i in range(t.m.ngeom):
        if t.m.geom(i).name.startswith(("nut_bound","m3_grip_","rear_collar_")):t.m.geom(i).friction[0]=cell["ring_grip_mu"]
    cap = min(cell['finger_cap_nm'],.060*.90*.30*240.) * 1.e6
    t.m.actuator_forcerange[8:11] = [-cap, cap]
    if mode.startswith("iss"):t.wire[91]=1.
    if mode.startswith(("zero","iss")):
        for model in [t.m, t.mk]:
            model.opt.gravity[:] = 0.0
    t.d.qacc_warmstart[:] = 0.0
    mj.mj_forward(t.m, t.d)
    return t, wire


def transport_gap(mu_design=.30):
    # Paired bench design envelope. W=1.8N includes the plug, depressed cable,
    # intermittently accelerated support and a gravity allowance. A 40 N mm
    # resisting moment is about 2.27 N tangent at 17.6 mm. Force capacity is
    # evaluated with a the design coefficient, 3 pads, lower-bound drive gain.
    normal=1.60*np.hypot(1.8,.040/.0176)/(3.*mu_design)
    return float(np.ceil((.191*normal/96.)/.0005)*.0005)


def evidence(t, i, wire, r, condition, cable_turn_deg):
    s = t.s
    r["line"] = wire
    w = survey(t, i, SEED, condition)
    r["axis"] = w
    pickup, r["center"] = tray_view(t, SEED, i, condition, wire)
    from .proof import fixture_snapshot
    global_view=fixture_snapshot(t,i,condition)
    if pickup is None:
        raise Terminate("PICK_VIEW")
    target = np.round(pickup / 0.25) * 0.25 + [0.0, 0.0, 0.5]
    r["target"] = target.tolist()
    dt0=t.d.time
    fly(t, target, True)
    refine_grip(t,i,condition,r,dt0)
    t.move("tare", t=0.25, load=(0.0, 0.0), observe=False)
    # An object already moving on the tray can consume the intended
    # pad displacement before closure. Compare the existing pre-grasp
    # observation with the lower working scale of the contact Jacobian.
    # Unknown departure azimuth and unknown friction must not be read.
    observed=r.get("open_hand")
    measured=float(np.linalg.norm(observed["center"])) if observed is not None else None
    normal_request=s.desired
    preload=normal_request
    if s.close==3 and measured is not None:
        # Convert an adverse observed shift into an added grasp budget
        # in joint units through the nominal 191 mm/rad pickup arm.
        opposed=t.opposed*measured
        need=s.ur*np.ceil(opposed/(191.*s.ur))
        preload=float(np.clip(need,normal_request,transport_gap(.18)))
    r["preload_choice"]=dict(measured_mm=measured,nominal_mm=191.*normal_request,opposed=t.opposed,
           nominal_rad=normal_request,command_rad=preload)
    s.desired=preload
    try:
        clamp=t.move("grip",t=s.delay_grip,grip=s.close,load=(0.0,0.0),observe=False)
    finally:
        s.desired=normal_request
    r["closure"] = int(clamp["stable_frames"])
    if r["closure"] < 24:
        raise Terminate("INCOMPLETE_CLOSURE")
    heading=r.get("grasp_heading_deg",0.)
    goal=tf(s.target)@rot([0.,0.,heading])@flip if heading else tf(s.target)@flip
    t.z8 = t.arm.ik(t.start, tf([0, 0, 8]) @ goal)
    if t.z8 is None:
        raise Terminate("NO_PROOF_IK")
    unsafe = initial_path(t)
    if unsafe:
        raise Terminate("FIRST_" + unsafe)
    photo1 = capture(t, t.d.qpos.copy(), i, 0, wire, condition)
    t.move("proof", t.z8, t=1.8, load=(0.0, 1.0))
    t.move("weigh", t=0.30)
    lift_clock=t.d.time
    photo2 = capture(t, t.d.qpos.copy(), i, 1, wire, condition)
    test = confirmed(photo1, photo2, t.d.ctrl[[8, 9, 10]].copy(),preload if s.close==3 else None)
    # Continue the physical hold during the nominal image-processing latency.
    t.move("picture_proof", t=0.20)
    r.update(test)
    if not test["proof_encoder"]:
        raise Terminate("FINGER")
    if not test["proof_seen"]:
        raise Terminate("LIFT_" + test["proof_optical"])
    if s.close==3:r["carry_gap_rad"]=preload
    t.lift()
    from .inhand import transport
    sol, est = transport(w,test)
    if sol["status"] != "OK":
        raise Terminate(str(sol["status"]))
    r.update(roll=sol["twist_end"], peak=sol["twist_peak"], plan_margin=sol["margin_deg"])
    if heading:
        # Include the net commanded pickup-to-lift rotation in addition
        # to the usual neutral-lift-to-fixture estimate. Take the
        # triangle inequality for the second leg; no free rotation.
        from .route import roll_stats
        a0=roll_stats(np.vstack((grid(t.start,t.z8,.005),grid(t.z8,LIFT,.005))),t.arm)
        r.update(roll=sol["twist_end"]+a0['twist_end'],peak=max(a0["twist_peak"],abs(a0['twist_end'])+sol["twist_peak"]),pre_roll=a0)
    if wire and r["peak"] > cable_turn_deg:
        raise Terminate("CABLE_LIMIT")
    mark = t.relative()
    for j, q in enumerate(sol["path"][1:-1]):
        t.move("route" + str(j), q)
    from .proof import above_socket
    from .inhand import observe_axis,predict
    images=[]
    for j in range(6):
        t.move("picture_hover"+str(j),t=.3 if not j else .1)
        images.append(above_socket(t,i,j,condition))
    result=observe_axis(images)
    interval=t.d.time-lift_clock-.25
    t.move("picture_axis",t=.20)
    r["hover_axis"]=result
    r["hover_seconds"]=interval
    last=sol["path"][-1]
    if result is not None:
        from .inhand import relative_fixture
        local=relative_fixture(global_view,result['common_mm'])
        r['rim_observation']=local
        # The wrist serves the gross approach. Observe the offset between
        # the actual grasp and fixture in one local camera coordinate system.
        # The second plane-normal estimate remains independent of roll.
        update=w.copy()
        if local is not None:
            update['center']=local['center']
            update['tilt']=.5*(np.array(w['tilt'])+local['tilt'])
        W,E=predict(update,test,result,interval)
        revised=t.arm.ik(t.last,W)
        if revised is not None and t.arm.margin(revised)>=1.5:
            if not planner().scene.verify(grid(t.last,revised,.005),docking=True)[0]:
                last,est=revised,E
                r["updated"]=True
    t.move("route_final",last)
    t.move("ready", t=0.5)
    # Retrospective only. Neither value is available to the controller.
    delta = param(inv(mark) @ t.relative())
    r.update(slip_mm=np.linalg.norm(delta[:3]), slip_deg=np.linalg.norm(delta[3:]), slip_yaw=delta[5])
    r["observer_transform"] = est.tolist()
    return est
