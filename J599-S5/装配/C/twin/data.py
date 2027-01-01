"""The model, measured surfaces and nominal geometry. Nothing here is an online observation."""

import json
from functools import cache
from pathlib import Path

import numpy as np

HOME = Path(__file__).resolve().parents[1]
DATA = HOME / "data"
ROOT = HOME
CAPTURES = DATA


def config(name):
    return json.loads((DATA / (name + ".json")).read_text(encoding="utf8"))


metadata = config("cameras")
plan = config("handoff")
roster = tuple(config("source")["link_order"])
K = np.asarray(metadata["wrist_K"], float)


@cache
def surface(name):
    if name.startswith("link_") and name[5:] in roster[8:]:
        return surface("finger_"+name[5:])
    with np.load(DATA / "surfaces.npz", allow_pickle=False) as f:
        v = f[name + "_v"]
        tri = f[name + "_f"]
    v.setflags(write=False)
    tri.setflags(write=False)
    return v, tri
