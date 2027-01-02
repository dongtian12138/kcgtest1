"""Compare the exact same handoff and checkpoint under a new stop law.
Keep the earlier in-air interpolation separate: its last inclination may
differ by one floating-point unit in a single rotation component."""
from 停转与确认 import *
def compare_stop(t,j,last,name):
    modes=['reenter_frame',name]
    homes=[branch(t,s,j,last)for s in modes];live=[buffer(d)for d,_ in homes]
    rec=[read(f)for _,f in homes];x,y=[r['start'] for r in rec]
    assert all(not u['scored'] and not u['from_tray'] for u in (x,y))
    for k in ('v','input','entry','end','state','trial','prior','offset','step','source','early','late'):
        assert x[k]==y[k],k
    common=spec('P78')['assembly']
    assert x['prototype']['program']==common['finish/continuous.cpp']
    for k in ('base','regulator','isolated_contact','optics'):
        assert x['prototype'].get(k)==y['prototype'].get(k)
    for a,(top,h),r in zip((x,y),homes,rec):
        assert sha(top/'登记.json')==r['prototype']
        assert all(sha(top/'输入'/k)==v for k,v in a['input'].items())
    shared={}
    for label,w,hop in sources:
        a,b=[raw(d/label,w)for d in live]
        eq=diff(a,b)
        assert all(sha(d/label)==z['signals'][label]['sha']for d,z in zip(live,rec))
        assert eq>0 and np.array_equal(a[:eq].view('u8'),b[:eq].view('u8'))
        shared[label]=dict(prefix=eq,hop=hop,sha=hashlib.sha256(memoryview(a[:eq])).hexdigest())
    q,h=loc(t,x['early'],x['late']);p=buffer(q)
    assert sha(h)==x['prior']
    ctrl=read(q/'登记.json')['policy']
    nominal=np.array(ctrl['steering'][6:8])
    old=np.array(ctrl['original'][6:8])
    final=old+(nominal-old)
    interp=dict(direct=nominal.tolist(),ramped=final.tolist(),abs_difference_rad=np.abs(final-nominal).tolist())
    probes={}
    for k,w in [('trace.csv.poses',31),('2.f64',22),('thread.f64',18)]:
        field=raw(p/k,w)[x['offset']:]
        current=raw(live[0]/k,w)
        n=min(len(field),len(current),shared[k]['prefix'])
        i=diff(field,current)
        probes[k]=dict(first_difference_in_old=i,common_new=n,
                       max_abs_to_comparison=float(np.abs(field[:n]-current[:n]).max()))
    trials=[]
    for (path,h),r in zip(homes,rec):
        force=raw(buffer(path)/'2.f64',22);arm=raw(buffer(path)/'trace.csv.sensing',14)
        idx=0;has=[]
        for part in r['motion']:
            if part['j']>j+2:break
            end=idx+part['steps'];f=force[idx:end,[19,13,7]]
            sensor=arm[arm[:,1]==part['j']]
            has.append(dict(j=part['j'],peak_N=f.max(0).tolist(),at_step=int(np.argmax(f)//3+idx),
                     max_delivered_moment_Nm=float(sensor[:,3].max())if len(sensor)else None,
                     max_stop_N=part['stop_peak_N'],end_mm=part['end_mm'],steps=part['steps']))
            idx=end
        trials.append(dict(mode=r['variant'],ref=sha(h),phase=has,events=r['events'],peak_N=r['peak_N'],
             peak100_N=r['peak100_N'],eligible=r['votes'],retained=r['retained3'],fixture=r['flange_samples']))
    record=dict(v='P78',t=t,j=j,last=last,score=False,reader=sha(Path(__file__)),joint_state=x['state'],
           common_fields=shared,offset_comparison=interp,first_differences=probes,branches=trials)
    write(O/'P78/停转对照'/f'{t}_{j}_{last}_{name}_同状态.json',record)
    print(name,[(k,d['prefix'])for k,d in shared.items()])
    for a in trials:
        print(a['mode'],[(r['j'],r['steps'],round(max(r['peak_N']),3),round(r['max_stop_N'],3))for r in a['phase']],[(r['index'],r['event'])for r in a['events']],a['retained'])
if __name__=='__main__':assert __debug__;compare_stop(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
