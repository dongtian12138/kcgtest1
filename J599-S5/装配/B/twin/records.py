"""Require internal agreement among independently saved records before postprocessing.
These integrity checks do not authenticate the origin of an archive.
"""

import csv
import json
import math

import numpy as np

FILES = {"history.csv", "parameters.json", "faces.json", "depth.npz", "coordinates.npz"}
FIELDS = ("candidate", "qualified", "extended", "conservative")


def guard(v, where):
    if not v:
        raise ValueError("仿真记录不一致 " + str(where))


def integral(x, where):
    v = float(x)
    guard(math.isfinite(v) and v.is_integer() and v >= 0, where)
    return int(v)


def close(v, q, label, tol=1.0e-7):
    guard(abs(v - q) < tol, label)


def history(folder, hz):
    with (folder / "history.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    steps = 0
    clock = {}
    for row in rows:
        k = row["stage"]
        guard(k and k not in clock, k)
        length = integral(row["steps"], k)
        t = float(row["end_s"])
        guard(length > 0, k)
        steps += length
        close(steps / hz, t, "阶段时刻 " + k)
        clock[k] = t
    return rows, steps, clock


def images(folder, frames, clock):
    names = [v["name"] for v in frames]
    guard(len(set(names)) == len(names), "图像编号")
    optics = json.loads((folder / "faces.json").read_text(encoding="utf8"))
    last = 0.0
    with np.load(folder / "depth.npz", allow_pickle=False) as z:
        required = {name + "_" + suffix for name in names for suffix in ("rays", "matrix", "z")}
        guard(set(z.files) == required and len(z.files) == len(required), "帧清单")
        for info in frames:
            k = info["name"]
            if k.startswith("socket"):
                cam = "wrist"
                stage = "focus" + k[6:]
            else:
                cam = "global"
                if k in ("tray","fixture"):
                    stage = "focus" + str(sum(n.startswith("socket") for n in names) - 1)
                elif k in ("before0","before1"):
                    stage = "capture"+k[-1]
                elif k == "proof0":
                    stage = "grip"
                elif k.startswith("hover"):
                    stage = "picture_"+k
                elif k == "proof1":
                    stage = "weigh"
                else:
                    raise ValueError("无效相机帧 " + k)
            guard(cam == info["camera"] and stage in clock, k)
            close(clock[stage], info["time_s"], k + " 曝光时刻")
            guard(info["time_s"] >= last, "图像时间倒退")
            last = info["time_s"]
            depth = z[k + "_z"]
            rays = z[k + "_rays"]
            M = z[k + "_matrix"]
            guard(
                depth.ndim == 2 and depth.size > 0 and list(depth.shape) == info["shape"],
                k + " 图像尺寸",
            )
            guard(rays.shape == (*depth.shape, 3) and np.isfinite(rays).all(), k + " 射线")
            guard(
                M.shape == (4, 4)
                and np.isfinite(M).all()
                and np.max(abs(M[3] - [0.0, 0.0, 0.0, 1.0])) < 1.0e-8,
                k + " 相机矩阵",
            )
            hit = np.isfinite(depth)
            guard(int(hit.sum()) == info["hits"] and not np.isnan(depth).any(), k + " 有效像素")
            close(hit.mean(), info["fraction"], k + " 有效像素占比", 1.0e-12)
    for channel in ("socket",):
        if channel in optics:
            actual = [n for n in names if n.startswith(channel)]
            guard(
                actual == [channel + str(j) for j in range(optics[channel]["views"])],
                channel + " 视角数",
            )
    return names


def trajectories(folder, steps, history_rows, entry, hz):
    expected = {f"stage_{i}" for i in range(len(history_rows))}
    if entry:
        expected.add("entry_" + entry["policy"])
    with np.load(folder / "coordinates.npz", allow_pickle=False) as p:
        guard(set(p.files) == expected and len(p.files) == len(expected), "采样轨迹清单")
        time = 0.0
        for i, r in enumerate(history_rows):
            v = p[f"stage_{i}"]
            guard(
                v.shape == (integral(r["samples"], r["stage"]), 44)
                and len(v) > 0
                and np.isfinite(v).all(),
                r["stage"],
            )
            close(v[0, 0], time, r["stage"] + " 起点")
            guard(
                np.all(np.diff(v[:, 0]) > 0) and v[-1, 0] < float(r["end_s"]), r["stage"] + " 采样时刻"
            )
            time = float(r["end_s"])
        if entry:
            h = hz // 20
            v = p["entry_" + entry["policy"]]
            n = integral(entry["ticks"], "入键步数")
            guard(v.shape == ((n + h - 1) // h, 31) and np.isfinite(v).all(), "入键轨迹")
            guard(np.max(abs(v[:, 0] - (steps + np.arange(len(v)) * h) / hz)) < 1.0e-7, "入键采样时刻")


def final_sample(folder, entry, hz):
    n = integral(entry["ticks"], "入键计时")
    close(n / hz, entry["elapsed_s"], "入键时长")
    guard(
        n > 0
        and entry["grip_steps"] == n
        and entry["updates"] == n // 8
        and entry["space_steps"] == n + 961,
        "控制时钟",
    )
    with (folder / "entry.csv").open(encoding="utf8") as f:
        prev = 0.0
        row = None
        for row in csv.DictReader(f):
            stamp = float(row["time"])
            guard(stamp > prev and stamp - prev <= 0.0250001, "接触采样时刻")
            prev = stamp
    guard(row and row["state"] == "end", "接触记录未终止")
    close(prev, n / hz, "接触记录时长")
    for k in ["x", "y", "z", "tx", "ty", "yaw"]:
        value = float(row[k])
        if k in ("tx", "ty", "yaw"):
            value = math.degrees(value)
        if k == "z":
            value = -value
        close(value, entry["end_" + ("depth" if k == "z" else k)], "末姿 " + k)
