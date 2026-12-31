"""Contact-only diagnostics in non-overlapping 100 ms windows. The
friction upper bound ignores axial sharing, digit limits and multi-point
coupling. Not a feasible command or a controller feature."""
from 进度 import *
def windows(d):
    y=raw(d/'2.f64',22);s=raw(d/'trace.csv.guard',78);m=raw(d/'trace.csv.sensing',14)
    ring=raw(d/'thread.f64',18);c=raw(d/'digits.f32.contact',30,4)
    u=raw(d/'digits.f32.split',24,4)
    assert len(y)==len(c)==len(ring)==len(u)and len(s)==len(m)
    assert (s[:,:2]==m[:,:2]).all()and np.all(np.diff(s[:,0])==32)
    first=int(s[0,0]-32)
    assert int(s[0,3]*7680+.5)==32
    rows=[]
    for a in sorted(set(s[:,1].astype(int))):
        ix=np.flatnonzero(s[:,1]==a)
        for j in range(0,len(ix)-23,24):
            w=ix[j:j+24];i=ix[j];start=int(s[i,0]-first)-32
            if s[i,2]not in (5.,6.) or start==0:continue
            part=slice(start,start+768)
            v=y[part];b=ring[part];q=s[w];l=m[w]
            assert len(v)==768
            z=c[part,:27].reshape(-1,3,9)[:,::-1].astype(float)
            t=u[part].reshape(-1,3,8)[:,::-1].astype(float)
            n=v[:,[17,11,5]]
            F=v[:,[19,13,7]]
            torque=v[:,[20,14,8]]*.001
            assert np.max(np.abs(torque+t[:,:,2]+t[:,:,3]))<2e-6
            if not n.any():continue
            pure=(n==v[:,[16,10,4]])&(n>0.)
            assert abs(.45*n-t[:,:,5]).max()<5e-5
            y0=y[start-1];theta=float(np.degrees(v[-1,3]-y0[3]))
            r=dict(index=a,mode=int(q[0,2]),sample_start=start,t_s=q[0,3]-1./240.,
                depth_mm=b[-1,16],feed_mm=b[-1,16]-ring[start-1,16],contact_min=int(b[:,13].min()),
                stop_min_N=b[:,10].min(),stop_peak_N=b[:,10].max(),encoder_deg=l[-1,5],wrist_delta_deg=m[i-1,5]-l[-1,5],
                ring_delta_deg=theta,wrist_N=l[:,2].mean(),wrist_Nm=l[:,3].mean(),
                true_Nm=torque.sum(1).mean(),geometry_Nm=-t[:,:,2].sum(1).mean(),friction_Nm=-t[:,:,3].sum(1).mean(),
                peak_N=F.max(),risk_N=q[:,58:61].max(),body_mixed_steps=int((v[:,[16,10,4]]!=n).any(1).sum()))
            # W = sum(N*r). Triangle inequality projected on the drive
            # tangent. Ring moment G and friction cone have to coexist.
            g=-t[:,:,2];f=-t[:,:,3];span=z[:,:,1]*.001
            bound=g+.45*np.sqrt(np.maximum(0.,span**2-g**2))
            if not r['body_mixed_steps']:
                r['geom_cone_bound_Nm']=bound.sum(1).mean()
                assert not (torque>bound+2e-5).any()
            else:r['geom_cone_bound_Nm']=None
            for k in range(3):
                j0=2-k;mask=pure[:,k];weight=n[mask,k].sum()
                def rate(x):
                    return None if weight==0 else float(x[mask].sum()/weight)
                a0=y[start-1:start+767,2]-half(d.relative_to(D).parts[0])
                items=dict(mean_N=F[:,k].mean(),max_N=F[:,k].max(),axial_N=-(t[:,k,0]+t[:,k,1]).mean(),
                    geom_Nm=g[:,k].mean(),friction_Nm=f[:,k].mean(),verified=int(mask.sum()),working_mm=rate(z[:,k,2]+a0*n[:,k]),
                    slip_mm_s=rate(z[:,k,7]),usage=None if weight==0 else rate(t[:,k,4])/.45,
                    bridge_Nm=q[:,16+j0].mean(),est_X_N=q[:,43+j0].mean(),est_Y_N=q[:,46+j0].mean(),
                    est_Z_N=q[:,49+j0].mean(),effort_rad=q[-1,64+j0])
                r.update({f'F{k+1}_'+label:x for label,x in items.items()})
            rows.append(r)
    return rows
def run(v,mode,*args):
    q=next((O/v/'同抓').glob('*/'+mode+'/*.json'))
    d=D/q.relative_to(O).with_suffix('')/'记录'
    check=read(q);assert check['receipt']==sha(d/'receipt.json') and not check['scored']
    rows=windows(d);assert rows
    folder=O/v/'转矩诊断';folder.mkdir(exist_ok=True)
    path=folder/(mode+'.csv')
    with path.open('w',encoding='utf-8')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader()
        for r in rows:writer.writerow({k:('%.9g'%x if isinstance(x,float)else x)for k,x in r.items()})
    data=dict(script=sha(Path(__file__)),source=sha(q),output=sha(path),rows=len(rows),
               raw={n:sha(d/n)for n in ('2.f64','thread.f64','trace.csv.guard','trace.csv.sensing','digits.f32.split','digits.f32.contact')})
    write(path.with_suffix('.json'),data)
    print(mode,len(rows),max(r['depth_mm']for r in rows),max(r['true_Nm']for r in rows))
if __name__=='__main__':assert __debug__;run(*sys.argv[1:])
