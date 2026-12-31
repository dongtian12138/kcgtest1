"""Retain a small, synchronous witness of thread unloading. Recreate
body and coupling transforms from recorded positions, independently
test mesh intersections, and check force consistency. No new motion."""
from pathlib import Path
import sys,math
import numpy as np,mujoco as mj
from 比对实参 import report,read,sha,write,root
from 起牙干涉 import forms,objects,shifted_pair
from 指令与驱动 import raw,table
from 同握验算 import digest
def check(U,v,tag,op):
    exp=U/v/'新策略/联试整程';d=exp/'整程'/tag;f=d/'finish';meter=d.with_name(tag+'-meter')
    rows=table(f/'trajectory.csv.forces')
    groups={};total=0
    for x in rows:
        j=int(x['index'])
        if j<0:continue
        groups[j]=total,total+int(x['steps']),x;total+=int(x['steps'])
    lo,hi,probe=groups[op]
    assert int(probe['act'])==12
    y=raw(meter/'2.f64',22);z=raw(f/'m2_steps.f64',18);a=raw(f/'trajectory.csv.poses',31);w=raw(meter/'pressure.f64',12)
    assert all(len(x)>hi for x in (y,z,w,a))
    touch=lo+int(np.flatnonzero(y[lo:hi][:,[4,10,16]].max(1)>0)[0])
    zero=lo+int(np.flatnonzero(z[lo:hi,9]==0.)[0])
    assert touch<zero<hi
    mesh=exp/'A/模型/finish/socket.bin';m=mj.MjModel.from_binary_path(str(d/'start/live.mjb'));q=mj.MjData(m)
    with np.load(d/'start/carry.npz')as arc:mj.mj_setState(m,q,arc['live'],mj.mjtState.mjSTATE_INTEGRATION)
    assert sha(mesh)==read(d/'input.json')['source']['finish/socket.bin']
    parts=objects(mesh)
    checks=[]
    selected=sorted(set([lo,touch-1,touch,touch+32,touch+64,*range(zero-12,zero+49),zero+128,zero+384,hi-1]))
    for index in selected:
        obs,alt=forms(m,q,a[index-1]);assert alt[0][0]=='recorded'
        assert abs(obs['body_depth_mm']-z[index,16])<1.e-7
        assert w[index,0]==y[index,0] and abs(y[index,0]-a[index,0])<1.e-8
        ij=shifted_pair(parts,alt[0][1],0.)
        checks.append(dict(i=index,dt_ms=(index-touch)*1000./7680,geometry=obs,transform=alt[0][1].tolist(),
            fcl_pairs=ij,gap_um=z[index,17]*1000 if abs(z[index,17])<1e5 else None,
            thread_N=z[index,9],hand_N=y[index,[19,13,7]].tolist(),pressure_error_N=w[index,2]))
    active=z[lo:hi];press=w[lo:hi]
    assert np.allclose(press[:,1],active[:,9]+active[:,10],atol=1.e-8,rtol=0.)
    # Sum the recorded three finger moments only about the actual hinge.
    angle=np.diff(y[lo-1:hi,3]);tau=y[lo:hi][:,[8,14,20]].sum(1)*.001
    out=report/v/'独立起步'/(tag+'_脱卡几何.json')
    doc=dict(source=sha(Path(__file__)),version=v,tag=tag,stage=op,act=int(probe['act']),sub=4,hz=7680,
        input=sha(d/'input.json'),surface=sha(mesh),code=sha(Path(__file__).with_name('起牙干涉.py')),
        fcl_reader=sha(root/'程序/壳体柔度/witness.py'),part_files={k:digest(r[lo:hi])for k,r in zip(('fingers','thread','pressure','pose'),(y,z,w,a))},
        range_zero_based=[lo,hi],first_hand=touch,first_zero=zero,thread_unload_ms=(zero-touch)*1000./7680,
        before_touch_thread_N=z[touch-1,9],all_unloaded_steps=int((active[:,9]==0).sum()),
        probe_change_mm=float(probe['depth1'])-float(probe['depth0']),probe_change_deg=math.degrees(float(probe['spin1'])-float(probe['spin0'])),
        direct_torque_hinge_work_J=float((tau*angle).sum()),
        largest_depth_step_um=float(np.max(abs(np.diff(active[:,16])))*1.e3),worst_gap_um=float(active[:,17].min()*1000),
        worst_complementarity_N=float(press[:,2].max()),worst_open_load_N=float(press[:,3].max()),worst_cone_N=float(press[:,5].max()),
        peak_hand_N=y[lo:hi][:,[19,13,7]].max(0).tolist(),samples=checks,source_intersection_tolerance='FCL binary intersection on the recorded pre-step triangle surfaces; finite compliance allows transient overlap',
        scored=False,simulator_only=True)
    write(out,doc)
    for key in ('first_hand','first_zero','all_unloaded_steps','thread_unload_ms','probe_change_mm','probe_change_deg','largest_depth_step_um','worst_gap_um','worst_complementarity_N','worst_open_load_N','peak_hand_N'):print(key,doc[key])
    prev=None
    for e in checks:
        if prev!=e['fcl_pairs'] or e['i']==zero:
            print(e['i']-zero,e['fcl_pairs'],round(e['geometry']['body_depth_mm'],6),e['gap_um'],e['thread_N'])
            prev=e['fcl_pairs']
if __name__=='__main__':
    assert __debug__;check(Path(sys.argv[1]).resolve(),*sys.argv[2:4],int(sys.argv[4]))
