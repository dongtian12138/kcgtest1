"""Independent verification of the actual fifth-edition physics and
diagnostics. The native classification of OTHER is never changed."""
from 公用 import *
import mujoco as mj
import numpy as np
from 进度 import lines,raw
def check(v,t):
    assert fifth(v)
    doc=spec(v)
    p,g,o=paths(v,t);m=cmodel(v)
    file=p/'start/live.mjb'
    model=mj.MjModel.from_binary_path(str(file))
    assert [model.nq,model.nv,model.ngeom,model.nmesh,model.nuserdata]==[30,29,1945,1944,1016]
    source=read(p/'input.json')
    mu=source['settings']['cell']['ring_grip_mu']
    assert source['scene']==read(o/'登记.json')['scene']
    assert mu==.45
    checks={}
    for label in ('nut_bound','rear_collar_','m3_grip_'):
        objects=[model.geom(i)for i in range(model.ngeom)if model.geom(i).name.startswith(label)]
        assert objects and all(u.friction[0]==mu for u in objects)
        assert all(u.bodyid[0]==model.body('ring').id for u in objects)
        checks[label]=len(objects)
        if label=='rear_collar_':
            assert len(objects)==28 and all(int(b.contype[0])!=0 for b in objects)
    assert np.allclose(model.joint('play').range,[-.525,.525],atol=1.e-15,rtol=0.)
    with np.load(p/'start/carry.npz')as a:
        data=mj.MjData(model)
        y=a['live']
        st=mj.mjtState.mjSTATE_INTEGRATION
        assert len(y)==mj.mj_stateSize(model,st)
        mj.mj_setState(model,data,y,st)
        q=np.empty_like(y);mj.mj_getState(model,data,q,st)
        assert np.array_equal(q,y) and len(data.userdata)==1016
        state=hashlib.sha256(data.userdata.tobytes()).hexdigest()
    master=published(v)
    verify=['finish/station.hpp','finish/plant.hpp','finish/insert_load.hpp','finish/socket.bin','finish/evaluate.py','main.py',
            'physics/coupling.hpp','physics/mate_tables.hpp','twin/tray.py','twin/sequence.py','twin/inhand.py','twin/dynamics.py',
            'physics/rod.hpp','physics/orbit.hpp','inspection.py','data/grasp.xml','data/surfaces.npz']
    # Numerical revision must have exactly the registered edit, its own
    # build hash, and its own input trace. The published branch remains
    # an exact byte match; this does not modify any scoring predicates.
    from 压力版本 import check as solver,verified_text,key as pressure
    mode=solver(doc)
    for key in verify:
        assert sha(master/key)==doc['original'][key]
        assert sha(m/key)==doc['assembly'][key]
        if key in source['source']:assert sha(m/key)==source['source'][key]
        if key==pressure and mode=='balance_after_limit':
            assert sha(O/v/'数值求解差异.patch')==doc['pressure_solver']['patch']
            assert (m/key).read_text()==verified_text((master/key).read_text())
            assert source['source'][key]==doc['pressure_solver']['assembled']
        else:assert sha(m/key)==sha(master/key)
    acc=read(O/'五版几何对照.json')
    assert acc['native']==acc['accelerated']and not acc['diff']
    for k,val in acc['header'].items():assert sha(m/'finish'/k)==val
    result=dict(version=v,case=t,model='S5-C',references={k:sha(m/k)for k in verify},experiment=sha(o/'登记.json'),
        state=state,entry=sha(file),parent=sha(p/'start/carry.npz'),userdata=1016,root=doc['root'],friction=mu,geometry=checks,
        play_mm=model.joint('play').range.tolist(),angular_bins=48,pairs=128)
    if mode!='published':
        result.update(solver=mode,pressure_published=doc['original'][pressure],pressure_used=doc['assembly'][pressure],
                      registered_change=doc['pressure_solver']['patch'],same_as_original=False)
    if (p/'manifest.json').exists():
        rr=g/'inlet.f64'
        if rr.exists():assert rr.stat().st_size%(6*8)==0
        a=raw(rr,6);n=len(a)
        stats=lines(p/'finish/trajectory.csv.forces')
        total=sum(int(x.get('extra_steps',0))for x in stats if int(x['index'])>=0)
        result.update(inlet_rows=n,inlet_force_steps=int(np.sum(a[:,3]>0))if n else 0,peak_inlet_N=float(a[:,3].max())if n else 0.,
          native_other_steps=total,arm_contact_stream_size=(p/'digits.f32.fixture').stat().st_size,
          extra=sha(rr)if rr.exists()else None,native_report=sha(p/'result.json'))
        write(o/'五版实装核对.json',result)
    print(t,model.nuserdata,checks,mu,result.get('inlet_rows','running'))
    return result
if __name__=='__main__':assert __debug__;check(*sys.argv[1:])
