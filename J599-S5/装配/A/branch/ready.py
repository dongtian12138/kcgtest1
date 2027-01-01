"""One upstream trajectory per experiment. All decisions come from twin.sequence.
Never open a pickle or an unverified data block for restoring an existing state.
"""

import json
import os
import platform
import sys
import tempfile
import time
from dataclasses import asdict
from functools import cache
from pathlib import Path

import numpy as np
from twin import design, dynamics, sequence, simulate
from twin.build import LIB, SRC, compile_unit, mj, sha
from twin.data import HOME, ROOT

MASK = mj.mjtState.mjSTATE_INTEGRATION
NAMES = ["parameters.json", "history.csv", "coordinates.npz", "depth.npz", "faces.json"]


def require(test, message):
    if not test:
        raise ValueError(message)


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def canonical(v):
    return (
        json.dumps(
            simulate.compatible(v), sort_keys=True, allow_nan=False, ensure_ascii=False, indent=2
        )
        + "\n"
    )


def save(path, buf):
    if not isinstance(buf, str):
        buf = canonical(buf)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf8", newline="", delete=False
    ) as f:
        f.write(buf)
    os.replace(f.name, path)


def inventory(folder):
    return {p.name: sha(p) for p in sorted(folder.iterdir()) if p.is_file() and p.name != "index.json"}


def seal(folder):
    save(folder / "index.json", inventory(folder))


def check(folder):
    x = read(folder / "index.json")
    require(x == inventory(folder), "记录缺失或内容有变 " + str(folder))
    return sha(folder / "index.json")


@cache
def host():
    import cv2
    import fcl
    import pandas
    import scipy
    from numpy.core import _multiarray_umath

    # Capture sorted library fingerprints. No absolute user paths in output.
    lib = {p.name: sha(p) for p in [LIB, Path(_multiarray_umath.__file__)]}
    for name in [
        "/libblas",
        "/libopenblas",
        "/libscipy_openblas",
        "/liblapack",
        "/cv2.",
        "/fcl.",
        "/embreex/",
    ]:
        for line in Path("/proc/self/maps").read_text().splitlines():
            if name not in line or "/" not in line:
                continue
            p = Path(line[line.index("/") :])
            if p.is_file() and p.name not in lib:
                lib[p.name] = sha(p)
    return dict(
        python=platform.python_version(),
        machine=platform.machine(),
        byteorder=sys.byteorder,
        numpy=np.__version__,
        scipy=scipy.__version__,
        pandas=pandas.__version__,
        cv2=cv2.__version__,
        fcl=getattr(fcl, "__version__", None),
        mujoco=mj.__version__,
        libraries=lib,
    )


@cache
def link():
    # Editing the entry-only policy normally leaves the independently linked
    # prefix binary identical. Never assume that an arbitrary header is harmless.
    lib = compile_unit("prefix")
    files = [
        *sorted((HOME / "data").glob("*")),
        *(HOME / "twin").glob("*.py"),
        SRC / "transit.cpp",
        SRC / "contact.hpp",
        Path(__file__),
    ]
    files = [
        p for p in files if p.is_file() and p.name not in ("criteria.py", "timeline.py", "clearance.py")
    ]
    cfg = dict(
        host=host(),
        mask=int(MASK),
        binary=sha(lib),
        seed=design.SEED,
        inputs={str(p.relative_to(ROOT)): sha(p) for p in files},
    )
    return cfg, lib


def state(m, d):
    v = np.empty(mj.mj_stateSize(m, MASK))
    mj.mj_getState(m, d, v, MASK)
    require(np.isfinite(v).all(), "积分状态包含非有限量")
    return v


def capture(dest, number, mode, condition, cell, offset=0.):
    """Atomic publication after the trajectory and camera archive are complete."""
    cfg, _ = link()
    require(not dest.exists(), "已有同名记录")
    before = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "payload"
        folder.mkdir()
        obs = {}
        t, wire = sequence.trial(number, mode, cell)
        # Preserve the full 360-degree scan, one degree per end for
        # following, and the original wrist travel allocation.
        free=max(0.,cell['cable_turn_deg']-cell['half_arc_deg']-abs(offset)-2.)
        t.pick_heading=float(np.sign(offset)*min(abs(offset),free))
        try:
            estimate = sequence.evidence(t, number, wire, obs, condition, cell['cable_turn_deg'])
        except dynamics.Terminate as exc:
            status = str(exc)
        else:
            status = "READY"
            require(t.events[-1]["stage"] == "ready", "搬运未完成")
            np.savez(
                folder / "state.npz",
                plant=state(t.m, t.d),
                servo=state(t.mk, t.twin),
                wire=t.wire,
                estimate=estimate,
            )
        if "roll" in obs:
            obs["plan_roll_deg"] = obs.pop("roll")
        frames = simulate.write_inputs(t, folder)
        steps = sum(int(q["steps"]) for q in t.events)
        require(abs(t.d.time - steps / t.s.hz) < 1.0e-6, "前段步数对不上")
        info = dict(
            mode=mode,
            index=number,
            cell=cell,
            line=wire,
            gravity=t.m.opt.gravity[2] * 0.001,
            condition=condition,
            seed=design.SEED,
        )
        before_record = dict(
            request=info,
            observations=obs,
            frames=frames,
            status=status,
            time_s=t.d.time,
            steps=steps,
            hz=t.s.hz,
            seconds=time.perf_counter() - before,
        )
        save(folder / "prefix.json", before_record)
        save(folder / "identity.json", cfg)
        seal(folder)
        folder.rename(dest)
    return check(dest)


def read_prefix(folder):
    tag = check(folder)
    require(
        read(folder / "identity.json") == link()[0],
        "前段程序、计算环境、模型或版本变化，请重建观察与搬运",
    )
    r = read(folder / "prefix.json")
    require((r["status"] == "READY") == (folder / "state.npz").is_file(), "状态与准入记录不符")
    return r, tag


def restore(folder):
    record, tag = read_prefix(folder)
    require(record["status"] == "READY", "该场景已在前段拒绝")
    s = record["request"]
    t, wire = sequence.trial(s["index"], s["mode"], s["cell"])
    require(wire == s["line"] and t.m.opt.gravity[2] * 0.001 == s["gravity"], "线缆或重力不符")
    cfg = read(folder / "parameters.json")
    t.s.target = tuple(cfg["target"])
    require(simulate.compatible(asdict(t.s)) == cfg, "初始参数与存档不一致")
    with np.load(folder / "state.npz", allow_pickle=False) as pack:
        for name, m, d in [("plant", t.m, t.d), ("servo", t.mk, t.twin)]:
            v = pack[name]
            require(v.shape == (mj.mj_stateSize(m, MASK),) and np.isfinite(v).all(), "积分字段不全")
            mj.mj_resetData(m, d)
            mj.mj_setState(m, d, v, MASK)
            mj.mj_kinematics(m, d)
            require(state(m, d).tobytes() == v.tobytes(), "积分状态还原误差")
        t.wire[:] = pack["wire"]
        require(pack["wire"].shape == (1280,) and np.isfinite(t.wire).all(), "线缆状态不符")
        estimate = pack["estimate"]
        require(
            estimate.shape == (4, 4)
            and np.isfinite(estimate).all()
            and estimate.tolist() == record["observations"]["observer_transform"],
            "抓取位姿不符",
        )
    require(t.d.time == record["time_s"] and t.s.hz == record["hz"], "时刻不符")
    return t, estimate


def request(t, record, item):
    return design.controller(
        record["request"]["index"],
        design.SEED,
        t.s,
        "packet_" + item["method"],
        span=item["arc"],
        goal=item["goal"],
        yaw_speed=item["speed"],
        budget=item["budget"],
        quant=0.1,
        tq=0.1,
        ft_force_res=0.05,
        ft_torque_res=0.5,
    )
