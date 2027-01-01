"""Fit a rim and its plane from depth, calibrated rays and a nominal transform.
This module has no import of the simulation or the original part poses."""

import numpy as np


def wrap(x):
    return (x + 180.0) % 360.0 - 180.0


class Reject(ValueError):
    pass


def linear(x, y, weight):
    try:
        return np.linalg.solve(x.T @ (weight[:, None] * x), x.T @ (weight * y))
    except np.linalg.LinAlgError as e:
        raise Reject("SINGULAR") from e


def fit_rim(p, slot):
    r0 = 18.94 if slot else 17.47
    radial = np.hypot(p[:, 0], p[:, 1])
    keep = (abs(radial - r0) < (4.3 if slot else 2.7)) & (p[:, 2] > -3.1) & (p[:, 2] < 2.5)
    p = p[keep]
    r = radial[keep]
    if len(p) < 240:
        raise Reject("NO_RIM")
    xy = p[:, :2]
    z = p[:, 2]
    B = np.c_[xy, np.ones(len(p))]
    # Find the forward annulus, including tilted or partially obscured faces.
    h = np.array([0.0, 0.0, np.percentile(z, 86)])
    for _ in range(7):
        error = z - B @ h
        weight = np.where(error > 0.0, 0.9, 0.1) / np.maximum(abs(error), 0.025)
        h = linear(B, z, weight)
    c = np.zeros(2)
    rad = r0
    for i in range(8):
        e = z - B @ h
        # Constrain the plane to the visible face rather than the long cylindrical side.
        w = (1.0 + (e / (0.34 if i < 3 else 0.24)) ** 2) ** -1.75
        if i > 2:
            rr = np.abs(r - r0)
            w *= 1.0 / (1.0 + (rr / (0.55 if slot else 0.31)) ** 6)
        if w.sum() < 120:
            raise Reject("WEAK_PLANE")
        h = linear(B, z, w)
        d = xy - c
        r = np.hypot(*d.T)
        A = np.c_[d / np.maximum(0.001, r[:, None]), np.ones(len(r))]
        rp = abs(r - r0)
        w2 = (1.0 + (e / 0.34) ** 2) ** -2 / (
            1.0 + (rp / (2.8 if i < 2 else (1.12 if slot else 0.82))) ** 4
        )
        dx, dy, dr = linear(A, r - rad, w2)
        c += np.array([dx, dy])
        rad = rad + dr
    e = z - B @ h
    q = (np.abs(r - r0) < (0.49 if slot else 0.27)) & (abs(e) < 0.8)
    if q.sum() < 150:
        raise Reject("WEAK_RIM")
    residual = np.percentile(abs(e[q]), 68)
    sectors = np.histogram(
        np.arctan2(xy[q, 1] - c[1], xy[q, 0] - c[0]), np.linspace(-np.pi, np.pi, 25)
    )[0]
    if (sectors >= 3).sum() < 15:
        raise Reject("SHORT_RIM")
    if residual > 0.42 or abs(rad - r0) > 0.38:
        raise Reject("UNSTABLE_RIM")
    if np.linalg.norm(c) > (3.5 if slot else 1.6) or np.linalg.norm(h[:2]) > 0.045 or abs(h[2]) > 1.8:
        raise Reject("OUT_OF_ROI")
    ctr = np.r_[c, c @ h[:2] + h[2]]
    axis = np.r_[-h[:2], 1.0]
    axis /= np.linalg.norm(axis)
    x = np.r_[1.0, 0.0, h[0]]
    x /= np.linalg.norm(x)
    R = np.array([x, np.cross(axis, x), axis]).T
    return ctr, R, residual, rad
