"""Depth dropouts, quantisation and calibration error. A second view shares its calibration."""

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

from .estimate import wrap
from .rays import K, pose

# White sd, quantisation, bias, loss, correlated sd, blocked arc, edge loss,
# extrinsic xyz/angle, principal point and relative focal error.
blocks = {
    "clean": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "standard": (0.15, 0.10, 0.10, 0.10, 0.04, 0.0, 0.0, 0.10, 0.020, 0.25, 0.0004),
    "occluded": (0.15, 0.10, 0.10, 0.10, 0.04, 90.0, 0.50, 0.10, 0.020, 0.25, 0.0004),
    "rough": (0.35, 0.25, 0.30, 0.20, 0.10, 45.0, 0.60, 0.20, 0.050, 0.5, 0.001),
    "uncalibrated": (0.15, 0.10, 0.10, 0.10, 0.04, 0.0, 0.0, 0.30, 0.100, 1.0, 0.002),
    "degraded": (0.60, 0.50, 0.45, 0.25, 0.20, 100.0, 0.80, 0.35, 0.12, 1.0, 0.002),
}


def disturb(d, tile, params, rng):
    sd, q, bias, loss, corr, arc, boundary, shift, turn, principal, focal = params
    if not any(params):
        return d.copy(), tile.dirs, tile.T
    c = rng.uniform(-1.0, 1.0, 11)
    broad = gaussian_filter(rng.normal(size=d.shape), 3)
    z = d + sd * rng.normal(size=d.shape) + bias * c[0] + broad * (corr / max(broad.std(), 1.0e-9))
    if q:
        z = np.rint(z / q) * q
    valid = rng.random(size=d.shape) > loss
    # Image-space sector and missing returns at discontinuities, independent of the true pattern.
    if arc:
        uv = tile.uv - tile.c
        phi = np.degrees(np.arctan2(uv[:, :, 1], uv[:, :, 0]))
        valid &= abs(wrap(phi - 180 * c[1])) > arc * 0.5
    if boundary:
        finite = np.minimum(d, 10000.0)
        edges = maximum_filter(finite, 3) - minimum_filter(finite, 3) > 0.9
        valid &= ~(edges & (rng.random(size=d.shape) < boundary))
    z[~valid] = np.inf
    shifted = tile.T @ pose(c[2:5] * shift, c[5:8] * turn)
    directions = tile.dirs.copy()
    directions[:, :, :2] = (directions[:, :, :2] - c[8:10] * (principal / K[0, 0])) / (
        1.0 + focal * c[10]
    )
    return z, directions, shifted


def sensor(d, f, params, seed, i, j, slot, common):
    # Keep calibration, depth bias and lens error *constant* across views.
    # Vary read noise, holes, and edge dropout. Also test a persistent blind sector.
    caseid = [seed, i, 70 + int(slot)]
    if j == 0:
        return disturb(d, f.tile, params, np.random.default_rng(caseid))
    c = np.random.default_rng(caseid).uniform(-1.0, 1.0, 11)
    c2 = np.random.default_rng(caseid + [j]).uniform(-1.0, 1.0, 11)
    c2[0] = c[0]
    c2[2:] = c[2:]
    if common:
        c2[1] = c[1]

    class Random:
        def __init__(self):
            self.rng = np.random.default_rng(caseid + [j])
            self.rng.uniform(-1.0, 1.0, 11)

        def uniform(self, *args):
            return c2

        def random(self, *args, **kw):
            return self.rng.random(*args, **kw)

        def normal(self, *args, **kw):
            return self.rng.normal(*args, **kw)

    return disturb(d, f.tile, params, Random())
