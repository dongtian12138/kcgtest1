"""End-to-end pose ledger. No state from this module enters control."""
import ctypes as ct
import os
import json
import numpy as np
import pandas as pd
import mujoco as mj
from twin.data import surface,roster
from twin.clearance import read, transforms
from twin.arm import H_B, B_W
from branch.ready import require
from native import build

def lines(folder):
    p=folder/'pickup'
    meta=json.loads((p/'prefix.json').read_text())
    times=pd.read_csv(p/'history.csv')
    yield read(p,'')[0],list(zip(times.stage,times.steps.astype(int)))
    a=folder/'start'
    z=np.load(a/'poses.npy',mmap_mode='r')
    n=int(json.loads((a/'start.json').read_text())['log']['ticks'])
    yield z,[('seek',n),('settle',960)]
    u=folder/'finish'
    phases=pd.read_csv(u/'trajectory.csv.forces')
    h=phases.loc[phases['index']>=0]
    y=np.memmap(u/'trajectory.csv.poses',dtype='<f8',mode='r').reshape(-1,31)
    yield y,[('s'+str(k),int(b)) for k,b in zip(h['index'],h.steps)]

def state(p,k):
    with np.load(p,allow_pickle=False) as f:
        return f[k][:31].copy()

def collect(folder):
    """Each early sample is before its step, each screw sample after its step."""
    h=folder/'finish'
    parts=list(lines(folder))
    groups=[g for _,g in parts]
    v,z,y=[rows for rows,g in parts]
    meta=json.loads((h/'request.json').read_text())
    sub=meta['sub']
    for rows,g in parts:
        require(len(rows)==sum(b for a,b in g) and rows.shape[1]==31,'物理记录条数')
        require(np.isfinite(rows).all(),'物理状态')
    mark=state(folder/'pickup/state.npz','plant')
    seam=state(folder/'start/carry.npz','live')
    close=state(h/'carry.npz','live')
    require(np.array_equal(z[0],mark),'取件到寻键的接续状态')
    require(np.array_equal(y[-1],close),'撤手末态不符')
    t=np.concatenate((v[:,0],z[:,0],[seam[0]]))
    require(np.max(np.abs(t-np.arange(len(t))/1920))<2e-7,'前段时钟不连续')
    require(np.max(np.abs(y[:,0]-seam[0]-(1+np.arange(len(y)))/(1920*sub)))<2e-7,'后段时钟不连续')
    names=[a for g in groups for a,_ in g]
    counts=[b for g in groups for _,b in g]
    counts[len(groups[0])+1]+=1
    a=np.vstack((v,z,seam[None],y))
    require(len(a)==sum(counts),'接续样本')
    return a,names,np.cumsum(counts)

def radii(cfg):
    r=[]
    for i,k in enumerate(roster):
        items=['link_']+(['finger_'] if i>=8 else [])
        r.append(max(np.max(np.linalg.norm(surface(prefix+k)[0],axis=1)) for prefix in items))
    # Rigid bounds here serve only the tool and coupling nut. Dynamic
    # harness motion is computed separately from the material ledger.
    L=48.
    r[8]=max(r[8],float(np.linalg.norm((H_B@B_W)[:3,3])))
    return np.array([*r,*([L]*22),*r[8:],*r[8:]],float)

def select(folder,v,config,maximum_dt=.025):
    m=mj.MjModel.from_binary_path(str(folder/'start/live.mjb'))
    d=mj.MjData(m)
    require(m.body(25).name=='instrumented_tool' and m.body(26).name=='ring','几何索引不符')
    fun=ct.CDLL(str(build('spans'))).spans
    ptr=ct.c_void_p
    fun.argtypes=[ptr,ptr,ptr,ct.c_long,ptr,ptr,ct.c_double,ptr,ptr]
    fun.restype=ct.c_long
    radii_mm=radii(config)
    # These are error budgets for conservative offline grouping. No limits on movement.
    tolerance=np.array([1.0]*8+[.32]*13+[1.5]*8+[.60]*13+[1.50]+[.35]*13+[.8]*13)
    rows=np.empty(len(v),dtype=np.int64)
    v=np.ascontiguousarray(v,dtype=float)
    error=np.zeros_like(radii_mm)
    n=fun(m._address,d._address,v.ctypes.data,len(v),radii_mm.ctypes.data,
          tolerance.ctypes.data,maximum_dt,rows.ctypes.data,error.ctypes.data)
    require(n>0 and n<=len(v) and np.isfinite(error).all() and (error<=tolerance).all(),'分段界')
    return rows[:n].copy(),error

def summarize(folder):
    data,names,ends=collect(folder)
    cfg=json.loads((folder/'pickup/parameters.json').read_text())
    ids,err=select(folder,data,cfg)
    original=ids.copy()
    ids=np.union1d(ids,np.r_[0,ends-1,ends[:-1]])
    z=data[ids]
    tags=np.asarray(names)[np.searchsorted(ends,ids,side='right')]
    require(len(z)==len(tags) and (np.diff(z[:,0])>0.).all(),'采样顺序')
    return dict(poses=z,rows=ids,bound_anchor=np.isin(ids,original),blocks=tags,displacement=err,ends=ends,labels=np.asarray(names))

if __name__=='__main__':
    import sys
    from pathlib import Path
    folder=Path(sys.argv[1]).resolve()
    result=summarize(folder)
    print(len(result['poses']),result['ends'][-1],np.round(result['displacement'],3))
    np.savez_compressed(folder/'path.npz',**result)
