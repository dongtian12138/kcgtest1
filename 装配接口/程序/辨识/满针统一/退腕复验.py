"""Crosscheck the release on exactly the same physical and control state.
Use an independent explicit Minkowski hull at the closest observed pair.
This only measures clearance. It does not alter collision response.
"""
from 法兰间距 import *
from 分支复查 import audit
from scipy.spatial import ConvexHull
def gap(m,d,source,ids):
    d.qpos[:]=source
    mj.mj_fwdPosition(m,d)
    def cloud(g):
        i=m.geom(g).id
        mesh=m.geom_dataid[i];start=m.mesh_vertadr[mesh]
        w=m.mesh_vert[start:start+m.mesh_vertnum[mesh]].astype(float)
        return w@d.geom_xmat[i].reshape(3,3).T+d.geom_xpos[i]
    a,b=map(cloud,ids)
    whole=(a[:,None]-b).reshape(-1,3)
    hull=ConvexHull(whole)
    n=hull.equations[:,:3];q=hull.equations[:,3]
    i=int(q.argmax());foot=-q[i]*n[i]
    if np.max(n@foot+q)<=1.e-9:return float(q[i])
    assert q[i]>0
    # Origin projects outside the extremal planar face. Test all
    # finite boundary edges, including their clipped endpoints.
    ends=hull.simplices[:,[0,1,0,2,1,2]].reshape(-1,2)
    x=whole[ends[:,0]];d=whole[ends[:,1]]-x
    t=np.clip(-(d*x).sum(1)/(d*d).sum(1),0.,1.)
    return float(np.linalg.norm(x+t[:,None]*d,axis=1).min())
def run():
    v='P60';t='C_L09';mode=['paired_window','guided_unload','clear_lift']
    folder=O/v/'松力轨迹'
    group='同抓/phase_grid+settled_share/{}/C_L09_209_213'
    p=paths(v,t)[0];m=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));d=mj.MjData(m);x,n=load(m,d,p)
    results=[];cover={}
    for test in mode:
        seq=group.format(test);u=D/v/seq/'记录';doc=O/v/(seq+'.json')
        r=read(doc);entry=read(u.parent/'登记.json')
        assert not entry['scored'] and entry==r['entry'] and not r['scored']
        assert r['receipt']==sha(u/'receipt.json')
        assert not read(u/'run.json')['warnings'] and not r['alerts']
        assert not (u/'cable_hand.f64').stat().st_size
        if not cover:cover=entry['signals']
        assert cover==entry['signals']
        y=get(v,u/'2.f64',22);h=get(v,u/'thread.f64',18);states=get(v,u/'trace.csv.poses',31)
        assert len(h)==len(y)==len(states) and r['held3'] and r['open']
        assert (h[:,13]==128).all() and (h[-23040:,[9,10,14]]>0).all() and not y[-23040:,[4,10,16,9,15,21]].any()
        assert int(lines(u/'trace.csv.departure')[-1]['packets'])==720
        z=audit(v,u,y,r)
        name='-'.join(seq.split('/'))+'_210'
        finite=folder/(name+'_有限面.json');plane=folder/(name+'.json')
        if not finite.exists():gauge(v,t,seq,210)
        if not plane.exists():observe(v,t,seq,210)
        view=read(finite);a=read(plane)
        assert view['pilot']==sha(doc)and a['source']==view['input']==sha(u.parent/'登记.json')
        assert view['geometry']==sha(HERE/'有限面间隙.hpp') and view['engine']==sha(HERE/'法兰间距.cpp')
        assert z['fixture_steps']==view['physical_steps']==view['geometry_steps']==a['fixture_step_count']
        assert np.allclose(z['segment_plug_fixture_peak_N'],a['max_all_net_N'],atol=1.e-5)
        i=a['offset'];assert view['tick']==a['step']
        checked=[]
        for j,pair in enumerate(view['closest_pairs']):
            if not pair:checked.append(None);continue
            at=i+round(view['at_min_ms'][j]*7.68)
            z0=gap(m,d,states[at-1,1:],pair)
            assert abs(z0-view['signed_mm'][j])<2.e-6,(test,pair,z0,view['signed_mm'][j])
            checked.append(z0)
        last=i+round(.6*7680)
        palm=m.body('frozen_hand').id
        def elev(q):
            d.qpos[:]=q;mj.mj_kinematics(m,d)
            return (d.xpos[palm]-x)@n
        heights=np.array([elev(q)for q in states[i-2:last-1,1:]])
        lift=heights-heights[1];velocity=np.diff(heights)*7680.
        forces=y[i:last][:,[19,13,7]]
        act=lines(u/'trace.csv.reserve')[-1]
        assert act['active']=='1'and act['valid']=='1'and act['alarm']=='0'
        proof=lines(u/'trace.csv.qualification')[-1]
        assert proof['current']=='1' and int(proof['challenge_n'])==600 and float(proof['actual_work_J'])>float(proof['required_J'])
        prefix={k:hashlib.sha256(memoryview(np.ascontiguousarray(a[:i]))).hexdigest()for k,a in [('fingers',y),('thread',h),('poses',states)]}
        if results:
            assert prefix==results[0]['unchanged_prefix'] and i==results[0]['same_steps_before_drain']
        print(test,'first',i,np.round(view['signed_mm'],4),'Fmax',np.round(z['segment_plug_fixture_peak_N'],3),
            'max wrist speed',round(velocity.max(),3),'minimum Z',round(lift.min(),3),flush=True)
        results.append(dict(mode=test,pilot=seq,**z,at_tick=a['step'],same_steps_before_drain=i,unchanged_prefix=prefix,
          proof_J=float(proof['actual_work_J']),threshold_J=float(proof['required_J']),exit_end_min_N=h[-23040:,10].min(),
          distance_mm=view['signed_mm'],independent_distance_mm=checked,
          closest_tick_ms=view['at_min_ms'],geometry=sha(finite),contact_ledger=sha(plane),source=sha(doc),official=False,
          palm_min_mm=lift.min(),peak_actual_outward_mm_s=velocity.max(),release_peak_plug_N=forces.max(0).tolist(),
          velocity_window_ms=[0,600],stop_min_drain_N=h[i:last,10].min(),paired=int(h[i:,13].min())))
    assert [q['fixture_steps']for q in results]==[44,0,0]
    assert [q['unobstructed']for q in results]==[False,True,True]
    write(folder/'三支路对照.json',dict(start=cover,physical_model=spec(v)['baseline'],
      reader=sha(Path(__file__)),collision_screen=sha(HERE/'分支复查.py'),unscored=True,results=results))
if __name__=='__main__':assert __debug__;run()
