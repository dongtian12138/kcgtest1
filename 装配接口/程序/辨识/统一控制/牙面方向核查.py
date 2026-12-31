"""Independent directional mesh checks around the first local unloading.
Keep applied normal load distinct from intersecting geometry. The radial
and oblique rays are not a global minimum-translation-distance solution."""
from pathlib import Path
import sys,math,numpy as np
from 比对实参 import sha,read,write,report,root
from 指令与驱动 import raw,maxrun
sys.path.insert(0,str(root/'程序/壳体柔度'))
from witness import objects,shifted_pair
def first_transition(parts,T,n,seed,which):
    assert abs(np.linalg.norm(n)-1.)<1.e-8
    def active(d):return which in shifted_pair(parts,T,d*n)
    assert active(0.)
    lo=0.
    # Mesh rays can be nonmonotone. Bracket the first sampled release
    # using 50 nm sampling and refine that interval only.
    for hi in np.arange(.00005,2*seed+.00005,.00005):
        if not active(hi):break
        lo=hi
    else:raise AssertionError('not bracketed')
    while hi-lo>1.e-11:
        mid=(lo+hi)/2
        if active(mid):lo=mid
        else:hi=mid
    assert active(lo) and not active(hi)
    return [lo*1000,hi*1000]
def inspect(U,v,t):
    out=report/v/'独立起步';bench=out/(t+'_脱卡步长.json');d=read(bench)
    p=U/'独立诊断'/v/t/'脱卡';mesh=U/v/'新策略/联试整程/A/模型/finish/socket.bin'
    assert d['code']==sha(Path(__file__).with_name('脱卡步长.py'))
    assert sha(mesh)==read(out/(t+'_起牙干涉.json'))['surface']
    objects0=objects(mesh);records=[]
    for r in d['results']:
        q=p/('pre'+str(r['before']))/str(r['factor']);hz=r['hz']
        assert sha(q/'thread.f64')==r['thread'] and sha(q/'2.f64')==r['finger']
        x=raw(q/'separation.f64',33);a=raw(q/'2.f64',22);g=raw(q/'thread.f64',18);b=raw(q/'pressure.f64',12)
        assert len(a)==len(b)==len(g)==r['steps']and np.allclose(g[:,9]+g[:,10],b[:,1],atol=1.e-7,rtol=0.)
        norm=a[:,[16,10,4]].sum(1);start=int(np.flatnonzero(norm>0)[0])
        un=g[:,9]==0;separate=g[:,0]==0
        def first(mask):return int(np.flatnonzero(mask)[0])if mask.any()else None
        def delay(mask):return (first(mask)-start)*1000./hz if mask.any()else None
        # Track the same pair, without using force to select the branch.
        pair=(2,0);ids=np.flatnonzero((x[:,1]==pair[0])&(x[:,2]==pair[1]));v0=x[ids,14:17]
        swaps=np.flatnonzero((abs(v0[:-1,2])<.1)&(abs(v0[1:,2])>.5))
        detail=[]
        if len(swaps):
            k=int(swaps[0]);indices=[int(v)for v in ids[k:k+2]];normals=[x[i,14:17].copy()for i in indices]
            for i in indices:
                row=x[i];T=row[20:32];ix=int(np.abs(a[:,0]-row[0]).argmin())
                assert abs(a[ix,0]-row[0])<1.e-8
                rays=[first_transition(objects0,T,n,row[13],pair) for n in normals]
                detail.append(dict(row=i,step=ix,time_s=row[0],normal=row[14:17].tolist(),branches=int(row[3]),depth_um=row[13]*1000.,
                   pose=T.tolist(),thread_N=g[ix,9],pressure_error_N=b[ix,2],
                   radial_um=rays[0],oblique_um=rays[1],oblique_minus_radial_nm=1000.*(np.mean(rays[1])-np.mean(rays[0]))))
        rec=dict(pre_steps=r['before'],factor=r['factor'],hz=hz,observed_ms=(len(a)-start)*1000./hz,
            touch=start,touch_time_s=a[start,0],pressure_at_touch=g[start,9],gap_at_touch_um=1000.*g[start,17],
            first_zero=first(un),zero_after_actual_touch_ms=delay(un),longest_zero_ms=maxrun(un)*1000./hz,
            first_without_triangle_crossings=first(separate),no_crossings_after_actual_touch_ms=delay(separate),
            longest_no_crossings_ms=maxrun(separate)*1000./hz,
            crossings_at_first_zero=int(g[first(un),0])if first(un)!=None else None,
            last_pressure_N=g[-1,9],last_depth_mm=g[-1,16],last_crossings=int(g[-1,0]),
            finger_normal_impulse_Ns=float(norm.sum()/hz),ring_moment_impulse_Nms=float(a[:,[8,14,20]].sum()*.001/hz),
            max_pressure_error_N=float(b[:,2].max()),max_open_load_N=float(b[:,3].max()),max_cone_deviation_N=float(b[:,5].max()),
            separation_file=sha(q/'separation.f64'),pressure=sha(q/'pressure.f64'),transition=detail)
        records.append(rec)
        print(r['before'],r['factor'],delay(un),delay(separate),round(g[-1,16],6),[(d['row'],d['oblique_minus_radial_nm'])for d in detail],flush=True)
    write(out/(t+'_分离方向.json'),dict(tag=t,version=v,source=sha(Path(__file__)),reference=sha(bench),geometry=sha(mesh),pair=[2,0],reader=sha(root/'程序/壳体柔度/witness.py'),
      diagnostic='Compare two fixed exit directions of the same mesh pair around the change. A zero load need not mean an open gap. Numerical brackets do not indicate physical precision.',
      scored=False,records=records))
if __name__=='__main__':assert __debug__;inspect(Path(sys.argv[1]).resolve(),*sys.argv[2:4])
