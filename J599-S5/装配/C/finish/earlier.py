"""Test every pre-step pose before the detailed three-start thread is enabled."""
from pathlib import Path
import ctypes as c, os
import numpy as np
from native import build
from drive import read
from path import lines
from branch.ready import require


def inspect(path):
    with np.load(path/'start/carry.npz',allow_pickle=False) as v:
        m,d=read(path/'start','live',v)
    stream=lines(path)
    rows=np.ascontiguousarray(np.vstack([next(stream)[0],next(stream)[0]]),dtype=np.float64)
    require(rows.shape[1]==31 and np.isfinite(rows).all(),'未接续的前段姿态无效')
    fn=c.CDLL(str(build('early'))).before
    ptr=c.c_void_p
    fn.restype=c.c_int
    fn.argtypes=[ptr,ptr,c.c_char_p,ptr,c.c_long,ptr]
    out=np.zeros(7)
    code=fn(m._address,d._address,os.fsencode(Path(__file__).with_name('socket.bin')),
            rows.ctypes.data,len(rows),out.ctypes.data)
    require(code==0 and np.isfinite(out).all(),'前段牙面检查失败')
    return dict(steps=len(rows),thread_samples=int(out[0]),other_samples=int(out[1]),
                within_mesh_spheres=int(out[2]),first_s=out[3] if out[3]>=0 else None,
                body_max_axial_mm=out[4],nut_max_axial_mm=out[5],
                min_active_gap_mm=out[6] if out[0] else None)
