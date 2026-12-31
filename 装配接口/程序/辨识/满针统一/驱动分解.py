"""High-rate *diagnostic* at a common window, separated from the
controller's causal wrist and pad estimates. No truth to control."""
from 进度 import *
def inspect(d,i):
    a=raw(d/'2.f64',22);h=raw(d/'thread.f64',18)
    w=raw(d/'trace.csv.guard',78)
    m=raw(d/'trace.csv.sensing',14)
    s=raw(d/'digits.f32.split',24,4).reshape(-1,3,8)[:,::-1]
    geom=raw(d/'digits.f32.contact',30,4)[:,:27].reshape(-1,3,9)[:,::-1]
    assert len(a)==len(h)==len(s)==len(geom)
    assert len(w)==len(m)and np.array_equal(w[:,:2],m[:,:2])
    table=lines(d/'trace.csv.forces')
    rec=next(k for k in table if int(k['index'])==i);assert int(rec['act'])==6
    first=sum(int(k['steps'])for k in table if 0<=int(k['index'])<i)
    last=first+int(rec['steps']);data=a[first:last]
    assert len(data)>=768
    t=data[:,8:21:6].sum(1)*.001
    sums=np.cumsum(np.r_[0.,t])
    k=(sums[768:]-sums[:-768]).argmax()+first
    zone=slice(k,k+768)
    W=geom[zone,:,1].astype('f8')*.001
    G=-s[zone,:,2].astype('f8');fr=-s[zone,:,3].astype('f8')
    upper=G+.45*np.sqrt(np.maximum(0.,W*W-G*G))
    T=a[zone,[20,14,8]]*.001
    diff=np.max(abs(G+fr-T));assert diff<2.e-6
    assert (T<=upper+.00002).all()
    z=s[zone,:,0]+s[zone,:,1];F=a[zone,[19,13,7]]
    pre=int(w[0,0])-round(w[0,3]*7680)
    ind=np.flatnonzero((w[:,0]>pre+k)&(w[:,0]<=pre+k+768))
    assert len(ind)==24 and (w[ind,1]==i).all()
    real=np.array([[float(x[a])for a in ['age','ring_mz','thread_mz','thrust_mz','pawl_mz']]for x in lines(d/'trace.csv') if int(x['index'])==i])
    low=(k-first)/7680.;q=real[(real[:,0]>low)&(real[:,0]<=low+.1)]
    drive=q[:,1:].mean(0)*.001
    u=w[ind,43:46][:,::-1];y=w[ind,46:49][:,::-1]
    return dict(start_s=low,task=i,snapshot=str(d.parent.relative_to(D)),data={x:sha(d/x)for x in
        ['trace.csv','trace.csv.forces','trace.csv.guard','trace.csv.sensing','2.f64','thread.f64','digits.f32.split','digits.f32.contact']},
        rows=len(data),primary_depth=float(rec['depth1']),stop_N=float(rec['max_stop']),at_peak_core_mm=h[k+767,16],contact_residual=diff,
        hand_Nm=T.sum(1).mean(),mean_normal_Nm=G.mean(0).tolist(),mean_friction_Nm=fr.mean(0).tolist(),mean_torque_Nm=T.mean(0).tolist(),
        mean_N=F.mean(0).tolist(),window_peak_N=F.max(0).tolist(),axial_on_nut_N=z.mean(0,dtype='f8').tolist(),
        upper_Nm=upper.mean(0).tolist(),margin_Nm=(upper-T).mean(0).tolist(),estimated_side_N=y.mean(0).tolist(),
        measured_radial_est_N=u.mean(0).tolist(),sampled_moments=dict(zip(['hand_on_nut','thread','thrust','detent'],drive.tolist())),
        signed_subsamples=len(q),measured_torque_Nm=float(m[ind,3].mean()))
def run(v,t,parent,b,e,i,methods):
    root=D/v/'后继'/parent/f'{t}_{b}_{e}'
    case=O/v/'后继'/parent/(root.name+'.json')
    assert read(case)['registration']==sha(root/'登记.json')
    station=root/'记录'/f'trace.csv.at_{i}'
    data={parent:inspect(root/'记录',i)}
    for name in methods:
        p=D/v/'同抓'/parent/name/f'{t}_{i}_{i+5}'
        receipt=read(p/'记录/receipt.json')
        assert receipt['source']==sha(station)and not receipt['scored']
        data[name]=inspect(p/'记录',i)
    for key,x in data.items():print(key,round(x['hand_Nm'],4),np.round(x['margin_Nm'],4),np.round(x['mean_N'],2))
    rec=dict(scored=False,reference=sha(station),trial=t,controller_input=False,code=sha(Path(__file__)),version=v,
          description='Upper bound from instantaneous observed contact normals and the nominal friction coefficient, summed without combined axial constraint. No prediction of achievable effort. Times relative to actual main stroke. 100 ms peak total window, not independent digit maxima.',records=data)
    write(O/v/('同抓传矩-'+t+'-'+str(i)+'.json'),rec)
if __name__=='__main__':assert __debug__;run(*sys.argv[1:4],*map(int,sys.argv[4:7]),sys.argv[7:])
