"""Offline decomposition of the largest ring-only loads. Contact records
are diagnostic only. Positive z is the original ring axis. The projected
in-plane magnitude is exact; radial and tangential shares are not inferred
from scalar normal loads. Form each row from the same simulation step.
"""
from 进度 import *
def inspect(v,t,j,mode=None,first=None,last=None,save=False):
    if mode:
        x=f'{t}_{first}_{last}'
        p=D/v/'试段'/mode/x/'记录';g=p
        times=p/'trace.csv';pre=0;f=O/v/'接触对照'/mode/(x+'_'+str(j)+'.json')
        ref=p/'receipt.json'
    else:
        p,g,o=paths(v,t)
        times=p/'finish/trajectory.csv';pre=sum((g/f'{i}.f64').stat().st_size//176 for i in (0,1))
        f=o/f'轴力_{j}.json';ref=o/'整程.json'
    motions=lines(Path(str(times)+'.forces'))
    turn=next(r for r in motions if int(r['index'])==j)
    n=sum(int(r['steps'])for r in motions if 0<=int(r['index'])<j)
    m=n+int(turn['steps'])
    assert n>0 or mode
    b=raw(g/'2.f64',22)[n:m]
    b0=raw(p/'digits.f32.contact',30,4)[pre+n:pre+m,:27].reshape(-1,3,9)[:,::-1].astype(float)
    q=raw(p/'digits.f32.split',24,4)[pre+n:pre+m].reshape(-1,3,8)[:,::-1].astype(float)
    assert len(q)==len(b)==len(b0)==m-n
    tips=b[:,[19,13,7]]
    normal=b[:,[17,11,5]]
    same=b[:,[16,10,4]]==normal
    assert np.max(np.abs((b0[:,:,3]-q[:,:,0]-q[:,:,1])[same]))<1.e-5
    planes=np.sqrt(np.maximum(0.,tips**2-b0[:,:,3]**2))
    readings=[]
    for k in range(3):
        i=int(tips[:,k].argmax())
        if not same[i,k] or normal[i,k]<=0.:
            readings.append(dict(finger=k+1,ring_only=False,peak=tips[i,k]))
            continue
        N=normal[i,k]
        before=b[i-1,2]if i else float(turn['max_play'])
        axial=b0[i,:,3]
        readings.append(dict(finger=k+1,ring_only=True,peak=tips[i,k],relative_step=i+1,
            time_s=(i+1)/7680,step=n+i+1,net_3=tips[i].tolist(),axial_3=axial.tolist(),axis_normal=q[i,k,0],
            axis_tangent=q[i,k,1],planar_N=planes[i,k],normal_N=N,pad=b0[i,k,0]/N,
            position_mm=(b0[i,k,2]/N+before-half(v)) if i else None,radius_mm=b0[i,k,1]/N,
            mu_N=q[i,k,5],tangent_sum_N=q[i,k,4],points=int(q[i,k,7])))
    doc=dict(v=v,t=t,j=j,mode=mode,primary=mode is None,stamp=sha(ref)if ref.exists() else None,
        script=sha(Path(__file__)),turn_steps=len(b),body_mm=float(turn['depth1'])-float(turn['depth0']),
        spin_deg=math.degrees(float(turn['spin1'])-float(turn['spin0'])),per_finger=readings,
        alarms=[z for z in lines(Path(str(times)+'.events'))if int(z['index'])==j and int(z['event'])>0])
    if save:
        assert doc['stamp']
        write(f,doc)
    chosen=max(readings,key=lambda z:z['peak'])
    if chosen['ring_only']:print(t,j,mode,chosen['finger'],round(chosen['peak'],2),np.round(chosen['axial_3'],2),round(chosen['planar_N'],2),
         round(chosen['tangent_sum_N']/chosen['mu_N'],4),round(doc['spin_deg'],3),round(doc['body_mm'],4))
    return doc
if __name__=='__main__':
    assert __debug__
    v,t,j=sys.argv[1:4]
    args=[sys.argv[4],int(sys.argv[5]),int(sys.argv[6])]if len(sys.argv)>6 else []
    inspect(v,t,int(j),*args,save='save'in sys.argv)
