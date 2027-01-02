"""Separate correction of the handoff axes from gear-clearance handling.
Only the frame passed to the same bounded P77 library may differ."""
from 轴系短段 import *
from 起点与独立整程 import diff
def pair(v,t,last):
    data=[];signals=[];root=O/v
    for tag in ('direct','axes'):
        top,out=work(v,t,tag,last)
        rec=read(out);d=buffer(top)
        cfg=read(top/'登记.json');geo=out.with_name(out.stem+'-外廓.json')
        force=out.with_name(out.stem+'-实转.json')
        assert rec['launch']==sha(top/'登记.json') and not rec['from_tray'] and not rec['scored']
        assert read(geo)['original']==read(force)['candidate']==sha(out)
        assert rec['last_complete']==last and not rec['steps_without_completed_action']
        assert rec['policy']['delivered']==cfg['policy']['delivered']
        ledger=read(force)['after']
        if not data:stamp=cfg
        else:
            assert {k:a for k,a in stamp.items()if k not in ('time','variant','policy')}=={k:a for k,a in cfg.items()if k not in ('time','variant','policy')}
            x,y=np.array(stamp['policy']['steering']),np.array(cfg['policy']['steering'])
            assert not np.array_equal(x[6:8],y[6:8])
            assert np.array_equal(x[:6],y[:6])and np.array_equal(x[8:],y[8:])
            assert cfg['policy']['delivered']==stamp['policy']['delivered']
        sample=raw(d/'2.f64',22);assert sha(d/'2.f64')==rec['initial_same_steps']['2.f64']['sha']
        h=sample[:,[19,13,7]]
        s=np.cumsum(np.vstack((np.zeros(3),h)),axis=0)
        avg=(s[768:]-s[:-768])/768
        data.append(dict(program=rec['policy']['control'],kind=tag,ledger=sha(out),orientation=sha(force),
           distance=sha(geo),samples=len(h),peak_N=h.max(0).tolist(),peak100_N=avg.max(0).tolist(),
           fixture_steps=rec['fixture_steps'],alerts=rec['guard'],end_mm=rec['end_depth_mm'],
           hands=[a for a in ledger if a['mode']==6],
           angle_deg=np.degrees(cfg['policy']['steering'][6:8]).tolist(),start_depth_mm=float(rec['actions'][0]['begin_mm']),
           turn_deg=sum(r['ring_motion_deg']for r in ledger if r['mode']==6),
           nominal_clearance_bound_mm=read(geo)['lower_mm']))
        signals.append(d)
    same={}
    for name,w,k in [('2.f64',22,1),('thread.f64',18,1),('trace.csv.guard',78,32),('trace.csv.sensing',14,32),('trace.csv.poses',31,1),('trace.csv.mesh',4,1)]:
        x,y=[raw(d/name,w)for d in signals]
        n=int(diff(x,y))
        brk=next(a for a in rec['actions']if a['end']>n*k)
        same[name]=dict(samples=n,interval_steps=k,action=brk['j'],mode=brk['mode'])
    # Inputs and loads were identical until the common release. Watch
    # the interval when the hand is moving between the two grasp sites.
    change=same['trace.csv.poses']['samples'];active=same['2.f64']['samples']
    assert change>=rec['actions'][3]['begin'] and change<active
    clean=[]
    for d in signals:
        q=raw(d/'2.f64',22);clean.append(int(np.count_nonzero(q[change:active,[16,10,4]])))
    write(root/'轴系短段'/('同起点-'+t+'.json'),dict(host=v,trial=t,last=last,reader=sha(Path(__file__)),scored=False,
         common_controls=stamp['prototype'],common_inputs=stamp['inputs'],equality_prefix=same,
         contact_samples_before_physical_divergence=clean,branches=data))
    print(t,same,'contacts',clean)
    for r in data:
        print(r['kind'],r['samples'],np.round(r['peak_N'],3),np.round(r['peak100_N'],3),round(r['turn_deg'],3),round(r['end_mm'],4),round(r['nominal_clearance_bound_mm'],3))
if __name__=='__main__':assert __debug__;pair(*sys.argv[1:3],int(sys.argv[3]))
