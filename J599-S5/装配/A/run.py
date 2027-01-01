"""Hands off from the camera and pickup path. No keyed orientation is read."""
from dataclasses import asdict
from branch.ready import require,read_prefix
from branch import validate
from challenge import study as s
import profiles, packets, evidence

RULES = ("sweep", "reverse", "window", "inset", "press", "wait", "level")

def recipe(method, goal, tuning, cell, planned_roll):
    tuning=profiles.validate(profiles.LEGACY if tuning is None else tuning)
    require(method in RULES and not isinstance(goal, bool) and 2.0<=goal<=7.85, "不支持的任务")
    # The planner knows how far it has turned the wrist, never the key phase.
    # Keep one degree of tracking travel, shared with the geometric screen.
    shift=tuning['axis_shift_deg']
    require(shift==0. or method in ('sweep','reverse'),'偏置的转动范围需要由中位起步')
    available=max(0., cell['cable_turn_deg']-abs(planned_roll)-1.-shift)
    return dict(
        method=method,
        requested_arc=cell["half_arc_deg"],
        shift=shift,
        redundancy=[tuning["redundancy_negative"],tuning["redundancy_positive"]],
        arc=min(cell["half_arc_deg"], available),
        cable_turn_deg=cell["cable_turn_deg"],
        goal=float(goal),
        speed=tuning['rate'],
        budget=cell["seconds"],
    )


def verify_prefix(path):
    meta, tag = read_prefix(path)
    validate.prefix(path, meta)
    labels = [v["name"] for v in meta["frames"]]
    require(
        all(x.startswith("socket") or x in {"hover"+str(k) for k in range(6)} or x in ("tray", "fixture", "before0", "before1", "proof0", "proof1") for x in labels),
        "意外的相机用途",
    )
    require(meta["request"]["line"] is True, "本入口只负责带缆模型")
    if meta["status"] == "READY":
        o = meta["observations"]
        require(
            "axis" in o and set(o["axis"]) == {"center", "tilt", "residual", "radius", "views"},
            "腕部观察字段",
        )
        require(len(o["axis"]["tilt"]) == 2 and len(o["axis"]["center"]) == 3, "轴线规格")
        require(
            labels
            == ["socket" + str(j) for j in range(o["axis"]["views"])] + ["tray", "fixture", "before0", "before1", "proof0", "proof1"] + ["hover"+str(k) for k in range(6)],
            "相机顺序",
        )
    return meta, tag


def preparation(folder, meta, job, opt, command, status):
    if status != "READY":
        return dict(result=status), None
    spec = dict(slot_deg=0.0, dx=0.0, dy=0.0, geometry=opt["geometry"])
    t, E, trial, screen, S, _ = s.start(folder / "pickup", meta, job, spec, command)
    if screen["result"] != "OK":
        return screen, None
    require(opt["fault"] == "none","不允许改变持件")
    params = asdict(trial) | dict(
        log=int(opt["trace"]),
        travel=job["arc"] + 1.0,
        image_x=command[0],
        image_y=command[1],
    )
    params.update({k:v for k,v in opt["tuning"].items() if k!="rate"})
    params["axis_shift_deg"]=float(t.roll_shift)
    return screen,(t,E,s.Input(**params),S)


