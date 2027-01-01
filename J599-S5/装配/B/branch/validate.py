"""Check relationships between files, the split tree and the limits used to run each policy.
These checks are a consistency test. Reproducing the dynamics needs a separate replay.
"""

from dataclasses import asdict

import numpy as np
from twin import design, records, sequence, simulate

from .ready import NAMES, inventory, read, require, restore


def prefix(folder, meta):
    flag = meta["status"] == "READY"
    names = set(NAMES) | {"prefix.json", "identity.json"} | ({"state.npz"} if flag else set())
    require(set(inventory(folder)) == names and meta["hz"] == 1920, "前段文件集或积分频率")
    history, n, clock = records.history(folder, meta["hz"])
    require(n == meta["steps"] and abs(n / 1920.0 - meta["time_s"]) < 1.0e-6, "前段步数")
    images = records.images(folder, meta["frames"], clock)
    records.trajectories(folder, n, history, None, meta["hz"])
    require(bool(history) and (history[-1]["stage"] == "ready") == flag, "前段终止位置")
    if flag:
        require({"tray", "proof0", "proof1", "socket0"}.issubset(images), "缺少抓取或搬运观测")
    else:
        require(meta["status"] not in ("DEPTH", "RUN", ""), "非法上游状态")
    s = meta["request"]
    require(
        s["mode"].split("_")[0] in ("earth", "zero","iss")
        and type(s["index"]) is int
        and 0 <= s["index"] < 2048
        and s["condition"] in ("standard", "rough", "occluded", "uncalibrated")
        and s["seed"] == design.SEED,
        "前段请求不符",
    )
    if flag:
        return restore(folder)[0]
    t, wire = sequence.trial(s["index"], s["mode"], s["cell"])
    cfg = read(folder / "parameters.json")
    t.s.target = tuple(cfg["target"])
    require(
        s["line"] == wire
        and t.m.opt.gravity[2] * 0.001 == s["gravity"]
        and simulate.compatible(asdict(t.s)) == cfg,
        "前段拒绝条件不符",
    )
    return t


