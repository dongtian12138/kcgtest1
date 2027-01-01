"""Record a real, ungraded pre-thread failure. Only count complete
physical rows. The final partial row and the missing mating step are
never converted to an assembled state or to zero reaction forces.
"""
from 试插平衡 import *
from 受力全窗 import worst
def analyze(v,t):
    p,g,o=paths(v,t);cfg=checkrun(v,t);reg=read(o/'登记.json')
    inc=read(p/'incomplete.json')
    assert not(p/'result.json').exists()and not(p/'finish').exists() and inc['status']=='UNVERIFIED'
    message=inc['message'];assert message=='ENTRY_S5 pressure iteration did not converge'
    assert message in p.with_suffix('.log').read_text()
    u=[raw(g/(str(j)+'.f64'),22)for j in (0,1)]
    n0,n1=map(len,u)
    assert read(p/'pickup/prefix.json')['steps']==n0 and n1>0
    for j,a in enumerate(u):
        assert (g/(str(j)+'.f64')).stat().st_size==176*len(a)
        assert np.allclose(np.diff(a[:,0]),1/1920.,atol=1.e-11,rtol=0.)
    assert abs(u[1][-1,0]-(n0+n1)/1920)<1.e-7
    stats=[]
    for k,idx in enumerate((19,13,7)):
        full=np.concatenate([a[:,idx] for a in u]);x=np.repeat(full,4)
        stats.append(dict(id='F'+str(k+1),levels=[float(worst(x,m)[0])for m in (0,1,10,100)],
               above30_ms=float((full>30.).sum()/1.92),at=float((full.argmax()+1)/1920.)))
    h=raw(p/'harness.f64',240);orbit=raw(p/'orbit.f64',42)
    assert reg['lab']=='轨道'and len(h)==len(orbit)>240 and np.all(np.diff(orbit[:,38])==1)
    assert np.max(abs(h[:,0]-orbit[:,0]))<1.e-7 and np.max(abs(h[:,237]))<1.e-10
    lengths=np.linalg.norm(np.diff(h[:,32:131].reshape(-1,33,3),axis=1),axis=2).sum(1)
    assert np.max(abs(lengths-550))<1.e-5
    cable=dict(orbit=True,complete_record=False,field=dict(height_m=read(p/'orbit.json')['height_m']),
       peak_wire_load_N=np.linalg.norm(h[:,10:13],axis=1).max(),motion_length_mm=[lengths.min(),lengths.max()],
       samples=len(h),orbit_sha=sha(p/'orbit.f64'),line_sha=sha(p/'harness.f64'))
    record=lines(p/'start/entry.csv')[-1]
    assert 0<=n1/1920.-float(record['time'])<.026
    evidence={str(f.relative_to(p.parent)):dict(size=f.stat().st_size,h=sha(f))for f in
      [g/'0.f64',g/'1.f64',p/'start/entry.csv',p/'start/entry.csv.feel',p/'start/entry.csv.part',p/'pickup/state.npz',p/'incomplete.json']}
    out=dict(complete=False,native_score=None,trial=t,version=v,assessment='solver_abort',stage='entry',
       message=message,trajectory=sha(p.with_suffix('.log')),program=cfg['program'],controller=reg['controller'],
       config=cfg['config'],table=cfg['table'],registered=sha(o/'登记.json'),scene=reg['scene'],from_tray=True,
       reader=sha(Path(__file__)),first_unfinished='entry',full_before_step=n0+n1,entry_steps=n1,pickup_steps=n0,
       partial_peak=stats,alerts=[],evidence=evidence,partial_end=dict(depth_mm=-float(record['z']),
             source='last periodic body pose',csv_relative_time_s=float(record['time']),state=record['state'],
             last_physical_s=u[1][-1,0],loaded_pairs=None,stop_N=None),
       environment=cable,fixture=(p/'digits.f32.fixture').stat().st_size//144,
       wire_count=(p/'cable_hand.f64').stat().st_size//320)
    write(o/'求解中止.json',out)
    print(t,n0,n1,record['state'],out['partial_end'],[s['levels'][0]for s in stats])
if __name__=='__main__':assert __debug__;analyze(*sys.argv[1:])
