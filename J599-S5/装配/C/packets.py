"""只重算 240 Hz 寻键控制器。依赖 Python、NumPy 和 C++17，无需物理库。"""

import argparse
import hashlib
import math
import os
import shutil
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path

import numpy as np

HOME = Path(__file__).resolve().parent
from profiles import CONTROL
NCONFIG=17+len(CONTROL)
HEAD = "arc_deg reserve_deg goal_mm seconds pos_mm ang_rad dt depart probe turn speed_deg_s image_x_mm image_y_mm feel " + " ".join(CONTROL)+" u0 u1 u2 screened_axis"
SENSOR = "tick age_s valid x_mm y_mm z_mm rx_rad ry_rad rz_rad fx_N fy_N fz_N mx_Nmm my_Nmm mz_Nmm finger1_rad finger2_rad finger3_rad"
REPLY = "state cmd_x_mm cmd_y_mm cmd_z_mm cmd_rx_rad cmd_ry_rad cmd_rz_rad finger1_goal_rad finger2_goal_rad finger3_goal_rad"


def require(flag, reason):
    if not flag:
        raise ValueError("控制记录 " + reason)


@cache
def engine():
    compiler = shutil.which(os.environ.get("CXX", "g++"))
    require(compiler and sys.byteorder == "little", "需要小端环境和 C++17")
    src = HOME / "control/replay.cpp"
    flags = [compiler, "-O3", "-fno-fast-math", "-std=c++17", "-Wextra", "-Wall", "-Wpedantic"]
    digest = hashlib.sha256(repr(flags).encode())
    digest.update(subprocess.check_output([compiler, "--version"]))
    for p in [src, *sorted(src.parent.glob("*.hpp"))]:
        digest.update(p.read_bytes())
    path = HOME / "bin" / ("replay-" + digest.hexdigest()[:24])
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            obj = Path(tmp) / "checker"
            subprocess.run([*flags, src, "-o", obj], check=True)
            os.replace(obj, path)
    return path


EVENTS = "first_touch_s scan_start_s detected_s direct proof witness stroke_at declared fall_at yield_t reversal_s reversed soft_edges stroke_bins brake_t".split()


def infer(config, samples, audit=None):
    """Only the task settings and received packets are passed to the executable."""
    n = len(samples)
    require(samples.shape == (n,18) and config.shape == (NCONFIG+1,), "长度或格式")
    # Same horizon as cell.validate and connector::Settings, measured in whole ticks.
    seconds,dt=float(config[3]),float(config[6])
    require(2. <= seconds <= 3600. and dt==1./240., "时钟或时限")
    maximum=math.floor(seconds/dt+.5)
    require(0 <= n <= maximum, "控制记录超过本次时限")
    for a in (config, samples):
        require(a.dtype == np.float64 and np.isfinite(a).all(), "数值异常")
    require(np.array_equal(samples[:, 0], np.arange(n)) and (samples[:, 2] == 1).all(), "序号或有效位")
    flag = subprocess.run(
        [engine()], input=config.tobytes() + samples.tobytes(), stdout=subprocess.PIPE, check=True
    )
    cut = n * 10 * 8
    stop = cut + 8 * len(EVENTS)
    require(stop < len(flag.stdout) <= stop + 60, "重放输出格式")
    if audit is not None:
        values = np.frombuffer(flag.stdout[cut:stop], dtype="<f8")
        for name, value in zip(EVENTS, values):
            require(abs(value - audit[name]) < 1.0e-7, "事件记录不符 " + name)
    return (
        np.frombuffer(flag.stdout[:cut], dtype="<f8").reshape(n, 10),
        flag.stdout[stop:].decode("ascii"),
    )


def check(config, samples, actions, outcome, audit=None):
    result, state = infer(config, samples, audit)
    require(actions.shape == result.shape and actions.dtype == result.dtype, "指令格式")
    different = (actions.view(np.uint64) != result.view(np.uint64)).any(axis=1)
    if different.any():
        raise ValueError(f"第 {different.argmax()} 拍重算不一致，序号从零开始")
    require(outcome == state, "控制器停止原因不同")
    return state


def collect(folder, record):
    tmp = folder / "entry.csv.part"
    raw = np.fromfile(tmp, dtype="<f8")
    require(raw.nbytes == tmp.stat().st_size and len(raw)>=NCONFIG, "截断")
    # Append the pre-selected elbow plan mode, never contact labels.
    config=np.r_[raw[:NCONFIG],float(record['elbow'][1]<-1.5)]
    points=raw[NCONFIG:].reshape(-1, 28)
    outcome = "RUN" if record["reason"] == "ARM_LIMIT" else record["reason"]
    np.savez_compressed(
        folder / "packets.npz",
        config=config,
        samples=points[:, :18],
        actions=points[:, 18:],
        outcome=outcome,
    )
    tmp.unlink()


def load(path):
    with np.load(path, allow_pickle=False) as z:
        require(
            set(z.files) == {"config", "samples", "actions", "outcome"} and len(z.files) == 4, "字段"
        )
        return z["config"], z["samples"], z["actions"], z["outcome"].item()


def validate(folder, x):
    """Bind the sensor-only replay to its parent. No plant truth goes to infer()."""
    cfg, u, y, outcome = load(folder / "packets.npz")
    a = x["entry"]
    p = x["input"]
    name = x["choice"]["method"]
    expected = np.array(
        [
            p["span"],
            p["travel"],
            p["goal"],
            p["budget"],
            p["quant"],
            p["tq"] * (math.pi / 180.0),
            p["cadence"],
            a["depart"],
            1.0,
            1.0,
            p["yaw_speed"],
            *x["command"],
            {"window": 4, "inset": 14, "sweep": 5, "reverse": 5, "wait": 9, "level": 10, "press": 4}[
                name
            ],
            *(p[key] for key in CONTROL),
        ]
    )
    require(np.array_equal(expected,cfg[:-4]) and cfg[-1]==float(a["elbow"][1]<-1.5) and a["updates"] == len(u), "设置与仿真不符")
    # All accepted standard samples are on the declared grids and have the time
    # stamp of the earliest component of the delayed packet.
    age = max(round(p["tdelay"] * 1920), round(p["delay"] * 1920) + 7) / 1920.0
    age += (math.ceil(1920/p["input_hz"])-1)/1920.
    require(np.all(np.abs(u[:, 1] - age) < 1.0e-12), "采样时刻与延迟不符")
    for off, scale in [(3, p["quant"]), (6, cfg[5]), (9, p["ft_force_res"]), (12, p["ft_torque_res"]),(15, math.pi/1440.)]:
        value = u[:, off : off + 3] / scale
        require((np.abs(value - np.rint(value)) < 1e-8).all(), "输入离开规定分档")
    reason = check(cfg, u, y, outcome, a)
    # An asynchronous arm-limit stop is external to this controller.
    require(reason == ("RUN" if x["reason"] == "ARM_LIMIT" else x["reason"]), "与终止记录不符")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path, help="某条分支的 packets.npz")
    cli.add_argument("--csv", type=Path, help="另存为表格，拒绝覆盖")
    args = cli.parse_args()
    c, u, y, reason = load(args.path)
    state = check(c, u, y, reason)
    print(f"复算 {len(u)} 拍，状态、六轴及三指指令逐值一致，寻键控制器末状态 {state}")
    if args.csv:
        with args.csv.open("x", encoding="utf-8") as out:
            np.savetxt(
                out,
                np.column_stack([u, y]),
                fmt="%.17g",
                delimiter=",",
                comments="",
                header=(SENSOR + " " + REPLY).replace(" ", ","),
            )
