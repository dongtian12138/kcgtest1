"""Frozen-contact diagnostic, no intervention. At actual high loads,
let each finger rescale all its simultaneous contacts by one nonnegative
factor. Maintain the axial resultant and torque about the sleeve. Compare
the mathematical minimax with the one computed from the last 240 Hz
sensor packet. Re-check the unprescribed net force and record losses.
This is not a commanded force, a dynamic prediction or a hardware bound."""
from 进度 import *
from 封存 import sample
from scipy.optimize import linprog

def scales(f,z,m):
    # Factors lie on 1 + t*n at row rank two. The minimum of an upper
    # envelope of three lines on an interval occurs at an intersection
    # or a boundary. Include unchanged loads as the first candidate.
    assert f.shape==z.shape==m.shape and f.ndim==2 and f.shape[1]==3
    assert np.isfinite(f).all()and (f>=0).all()
    n=np.cross(z,m);size=np.linalg.norm(n,axis=1)
    s=np.linalg.norm(z,axis=1)*np.linalg.norm(m,axis=1)
    valid=(size>1.e-10*s)&(size>0)&(f.min(1)>0)
    n=np.divide(n,size[:,None],out=np.zeros_like(n),where=valid[:,None])
    g=f*n
    def ratio(a,b):return np.divide(a,b,out=np.zeros_like(b),where=np.abs(b)>1.e-12)
    opt=[np.zeros(len(f))]
    for k in range(3):
        opt.append(ratio(-1.,n[:,k]))
        j=(k+1)%3
        opt.append(ratio(f[:,j]-f[:,k],g[:,k]-g[:,j]))
    t=np.stack(opt,axis=1)
    x=1.+t[:,:,None]*n[:,None,:]
    max_f=np.max(x*f[:,None,:],axis=2)
    max_f[(x<-1.e-10).any(2)]=np.inf
    best=np.maximum(0.,x[np.arange(len(f)),np.argmin(max_f,axis=1)])
    assert np.max(abs(np.sum((best-1.)*z,axis=1)),initial=0.)<1.e-6
    assert np.max(abs(np.sum((best-1.)*m,axis=1)),initial=0.)<1.e-6
    assert np.all((best*f).max(1)<=f.max(1)+1.e-8)
    return best,valid

def lp(f,z,m,a):
    # Independent check at the largest physical maxima.
    cost=[0.,0.,0.,1.]
    eq=np.column_stack([np.array([z,m]),np.zeros(2)])
    mat=np.column_stack([np.diag(f),-np.ones(3)])
    result=linprog(cost,A_ub=mat,b_ub=[0.,0.,0.],A_eq=eq,b_eq=eq.sum(1),bounds=(0.,None),method='highs')
    assert result.success and abs(result.fun-max(a*f))<1.e-6
    return abs(result.fun-max(a*f))

def quant(x):
    return dict(zip(('p05','median','p95','max'),map(float,np.quantile(x,[.05,.5,.95,1.]))))

def inspect(v,t):
    p,g,o=paths(v,t);doc=read(o/'整程.json');r=read(o/'合力采样对照.json')
    manifest=read(p/'manifest.json')
    assert doc['short_verified']and sha(p/'result.json')==doc['record']
    assert sha(o/'指力口径.json')==r['source'] and read(o/'登记.json')['program']==spec(v)['root']
    q=sample(v,t,'主试/finish/trajectory.csv.guard',78)
    assert hashlib.sha256(memoryview(q)).hexdigest()==manifest['finish/trajectory.csv.guard']
    actual=sample(v,t,'监测/2.f64',22)
    assert len(actual)==doc['steps_7680'] and np.array_equal(q[:,0],32*np.arange(1,len(q)+1))
    assert hashlib.sha256(memoryview(actual)).hexdigest()==read(o/'指力口径.json')['channels']['finish']['digest']
    n=len(q);x=actual[32:32*n,7:20:6].reshape(n-1,32,3)
    h=x.max(2);point=h.argmax(1)
    all_hot=np.flatnonzero(h.max(1)>30.)
    at=(all_hot+1)*32+point[all_hot]
    rows=actual[at]
    # Only single-sleeve support by all three, no mixed contacts.
    active=rows[:,[5,11,17]]
    clean=((rows[:,[4,10,16]]==active)&(active>0.)).all(1)
    assert not rows[:,[9,15,21]].any()
    ids=all_hot[clean];at=at[clean];rows=rows[clean]
    f=rows[:,[7,13,19]];mag=f.max(1)
    offset=round(float(lines(p/'finish/trajectory.csv.forces')[0]['t0'])*1920.)
    def get(name,width):
        src=sample(v,t,'主试/'+name,width,'<f4')
        assert hashlib.sha256(memoryview(src)).hexdigest()==manifest[name]and len(src)==len(actual)+offset
        return src[at+offset].astype('f8')
    digits=get('digits.f32',24);contact=get('digits.f32.contact',30)
    vector=digits[:,15:].reshape(-1,3,3)
    assert np.max(abs(np.linalg.norm(vector,axis=2)-f))<5.e-5
    # The pressure ledger uses +axis. The torque ledger calls driving CW positive.
    z=contact[:,3:27:9];m=-contact[:,6:27:9]
    assert np.max(abs(m-rows[:,[8,14,20]]*.001))<1.e-5
    a,ok=scales(f,z,m)
    assert ok.all()
    # The real controller receives no contact channel. Estimate the
    # *same* prescription on the last delivered packet, before the peak.
    packets=q[ids]
    assert np.all((at>=packets[:,0]) & (at<packets[:,0]+32))
    measured,estimable=scales(packets[:,58:61],packets[:,49:52],packets[:,55:58])
    # If a factor on a barely resolved digit is large, leave it visible
    # in the raw stress test. We do not clip a mistake into an improvement.
    def errors(b):
        changes=b-1.
        drift=np.einsum('ij,ijk->ik',changes,vector)
        return dict(maximum_N=(f*b).max(1),
           resultant_change_N=np.linalg.norm(drift,axis=1),torque_change_Nm=(changes*m).sum(1),
           thrust_change_N=(changes*z).sum(1),improvement_N=mag-(f*b).max(1))
    oracle=errors(a);sensor=errors(measured)
    # If the original 3D net force must also remain identical, directions
    # with three independent columns leave no nonzero scalar correction.
    ranked=np.linalg.matrix_rank(np.concatenate([vector/np.maximum(1.,f[:,:,None]),
        (m/np.maximum(1.,f)*1000./24.)[:,:,None]],axis=2),tol=1.e-6)
    indices=np.argsort(-mag)[:min(8,len(mag))]
    check=max(lp(f[k],z[k],m[k],a[k]) for k in indices)
    i=int(indices[0]);true_peak=max(doc['peak'])
    lead=dict(physical_step=int(at[i])+1,previous_step=int(packets[i,0]),action=int(packets[i,1]),
          includes_true_peak=bool(abs(mag[i]-true_peak)<1.e-5),original_N=f[i,::-1].tolist(),
          axis_N=z[i,::-1].tolist(),physical_moment_Nm=m[i,::-1].tolist(),
          best_factors=a[i,::-1].tolist(),last_packet_factors=measured[i,::-1].tolist(),
          best={k:float(x[i])for k,x in oracle.items()},last_packet={k:float(x[i])for k,x in sensor.items()})
    summary=dict(t=t,version=v,stage='finish',scored=False,control_changed=False,notes='F1 F2 F3',
        force_sources={k:manifest[k]for k in ('digits.f32','digits.f32.contact','finish/trajectory.csv.guard')},
        trial=sha(o/'整程.json'),review=sha(Path(__file__)),high_packets=len(all_hot),clean_packets=len(at),
        estimated_rank_two=int(estimable.sum()),fixed_resultant_rank_three=int((ranked==3).sum()),
        oracle_quantiles={k:quant(x)for k,x in oracle.items()},sensor_quantiles={k:quant(x)for k,x in sensor.items()},
        sensor_worse=int((sensor['improvement_N']<-1.e-6).sum()),reconstructed_lp_count=len(indices),lp_error_N=float(check),peak=lead)
    write(O/v/'分配边界'/(t+'.json'),summary)
    print(t,len(at),len(all_hot),lead['includes_true_peak'],'peak',round(mag[i],3),'frozen',round(oracle['maximum_N'][i],3),
          'lat',round(oracle['resultant_change_N'][i],2),'measured',round(sensor['maximum_N'][i],3),
          'worse',summary['sensor_worse'],'rank3',summary['fixed_resultant_rank_three'],flush=True)
    return summary

if __name__=='__main__':
    assert __debug__
    for t in sys.argv[2:]:inspect(sys.argv[1],t)
