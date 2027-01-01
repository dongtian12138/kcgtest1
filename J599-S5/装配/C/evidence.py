import packets
import numpy as np

FIELDS = ["step", "stage"]
for col in ["wrist", "transport", "packet", "filtered", "encoder", "cmd", "pose", "socket", "slip"]:
    FIELDS += [col + "_" + a for a in "xyzabc"]
FIELDS += ["key" + str(j) for j in range(5)] + [
    "normal",
    "penetration",
    "wire_radians",
    "wire_torque",
    "obstacle",
    "speed",
    "plateau",
    "loaded",
    "mean_z",
    "fall",
    "yield",
    "bins",
    "start_z",
    "event",
    "first",
    "begin",
    "witness",
]
assert len(FIELDS) == 78


def compress(path, k):
    packet = packets.load(path / "packets.npz")
    x = path / "entry.csv.feel"
    v = np.fromfile(x, dtype="<f8").reshape(-1, len(FIELDS))
    samples, actions = packet[1:3]
    a = v[7::8] if k == 2 else v
    assert np.array_equal(a[:, 0], np.arange(1, len(a) + 1) * 8)
    assert np.array_equal(a[:, 14:20], samples[:, 9:15])
    assert np.array_equal(a[:, 26:32], samples[:, 3:9])
    assert np.array_equal(a[:, 32:38], actions[:, 1:7])
    assert np.array_equal(a[:, 1], actions[:, 0])
    np.savez_compressed(path / "tap.npz", columns=np.array(FIELDS), values=a)
    # Pilot only. All steps near the first event, for comparing actual and measured wrenches.
    if k == 2:
        ev = np.flatnonzero(v[:, 74] >= 0)
        if not len(ev):
            ev = np.flatnonzero(v[:, 1] == 5)
        i = ev[0] if len(ev) else len(v) - 1920
        np.savez_compressed(
            path / "detail.npz", columns=np.array(FIELDS), values=v[max(0, i - 4 * 1920) : i + 4 * 1920]
        )
    x.unlink()
