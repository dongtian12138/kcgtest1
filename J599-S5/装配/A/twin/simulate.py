"""A single continuous free-grasp trial. Write physical evidence before grading."""

import hashlib
import json
import math
from dataclasses import asdict

import numpy as np
import pandas as pd


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def compatible(value):
    if isinstance(value, dict):
        return {k: compatible(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [compatible(q) for q in value]
    if isinstance(value, np.ndarray):
        return compatible(value.tolist())
    if isinstance(value, np.generic):
        return compatible(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def emit(path, obj):
    path.write_text(
        json.dumps(compatible(obj), allow_nan=False, indent=2, ensure_ascii=False) + "\n",
        encoding="utf8",
    )


def write_inputs(t, folder):
    emit(folder / "parameters.json", asdict(t.s))
    pd.DataFrame(t.events).to_csv(folder / "history.csv", index=False)
    trajectories = {"stage_" + str(i): x for i, x in enumerate(t.traces)}
    trajectories.update({"entry_" + k: x for k, x in t.entry.items()})
    np.savez_compressed(folder / "coordinates.npz", **trajectories)
    packets = {}
    captures = []
    for name, (z, r, c, stamp) in t.images.items():
        valid = np.isfinite(z)
        for key, a in [("z", z), ("rays", r), ("matrix", c)]:
            packets[name + "_" + key] = a
        captures.append(
            dict(
                name=name,
                camera="wrist" if name.startswith("socket") else "global",
                time_s=stamp,
                shape=z.shape,
                hits=valid.sum(),
                fraction=valid.mean(),
            )
        )
    np.savez_compressed(folder / "depth.npz", **packets)
    emit(folder / "faces.json", t.fits)
    return captures
