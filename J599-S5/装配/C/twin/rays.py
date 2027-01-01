"""Synthetic optical z in millimetres on original triangles. No image labels are sent to the estimators."""

from functools import lru_cache

import numpy as np
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
from scipy.spatial.transform import Rotation

from .data import K, surface


def pose(translation, angles=(0.0, 0.0, 0.0)):
    a = np.eye(4)
    a[:3, 3] = translation
    a[:3, :3] = Rotation.from_euler("XYZ", angles, degrees=True).as_matrix()
    return a


class Tile:
    def __init__(self, T, radius):
        T = np.array(T)
        self.T = T
        p = -T[:3, :3].T @ T[:3, 3]
        c = K @ p / p[2]
        self.c = c[:2]
        width = int(np.ceil(K[0, 0] * radius / (p[2] - radius)))
        u0, v0 = np.maximum(np.round(self.c).astype(int) - width, 0)
        u1, v1 = np.minimum(np.round(self.c).astype(int) + width, [1280, 720])
        assert u1 > u0 and v1 > v0
        self.bbox = (u0, v0, u1, v1)
        v, u = np.mgrid[v0:v1, u0:u1] + 0.5
        self.uv = np.dstack([u, v])
        self.shape = (v1 - v0, u1 - u0)
        self.dirs = np.dstack([u, v, np.ones_like(u)]) @ np.linalg.inv(K).T


class Mesh:
    def __init__(self, v, f):
        self.scene = EmbreeScene()
        self.tris = TriangleMesh(
            self.scene,
            np.ascontiguousarray(v, dtype=np.float32),
            np.ascontiguousarray(f, dtype=np.int32),
        )
        self.size = len(f)

    def depth(self, tile, T=None, indices=None):
        if T is None:
            T = tile.T
        dirs = tile.dirs.reshape(-1, 3)
        if indices is not None:
            dirs = dirs[indices]
        v = np.asarray(dirs @ T[:3, :3].T, dtype=np.float32, order="C")
        org = np.full(v.shape, T[:3, 3], np.float32)
        z = np.asarray(self.scene.run(org, v, query="DISTANCE"), float)
        if indices is None:
            z = z.reshape(tile.shape)
        return np.where((z > 20) & (z < 10000), z, np.inf)


@lru_cache
def usd(name):
    return Mesh(*surface(name))


class Frame:
    def __init__(self, tile, static):
        self.tile = tile
        self.static = static

    def render(self, body, nut):
        c = self.tile.T
        plug = usd("body").depth(self.tile, np.linalg.inv(body) @ c)
        ring = usd("nut").depth(self.tile, np.linalg.inv(nut) @ c)
        return np.minimum(np.minimum(plug, ring), self.static)
