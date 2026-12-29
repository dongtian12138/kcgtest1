"""Boundary-state continuity across control ticks, checked against one batch."""
from j599.dynamics import *
from time import perf_counter
out=data.parent/'验证/力学'
results=[]
for m in "ABC":
    c=Setup.for_build(m)
    t,p=experiment(3.,.001)
    a=run(p,c,substeps=64)
    z=Rig(c,substeps=64);first=0;chunks=[]
    # Split in the rising tooth, at the hard stop, during release, and on the return branch.
    for j in [13,57,1539,2001,2622,3040,3132,3299,3500,3712,3941,4129,4357,4516,4621,5531,len(a)]:
        chunks.append(z.advance(p[first:j+1]))
        first=j
    err={k:float(np.max(abs(a[k]-np.concatenate([q[k]for q in chunks])))) for k in columns}
    print(m,max(err.values()),err['D'],err['normal_thread'])
    assert max(err.values())<1.e-10
    results.append(dict(version=m,socket_metal=c.socket_metal,populated=c.populated,n=len(a),max_error=err))
z=Rig();tic=perf_counter()
for j in range(200):z.step(sleeve_N=1.0,drive_k=2000.,angle_rad=start_angle(),drive_damping=8.,axial_damping=.075)
print('avg wall us/tick (host only)',(perf_counter()-tic)*5000)
(out/'连续性.json').write_text(json.dumps(results,indent=2))
