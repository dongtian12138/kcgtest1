"""Replay the *force balance arithmetic* without running the controller,
MuJoCo, contact detection or any previously saved code. No sensor data.
"""
import numpy as np,hashlib,json,argparse
from pathlib import Path
def one(x,q):
    assert np.all(np.isfinite(x))
    dt=x[0];n,m,c=map(int,x[1:4]);at=4
    assert n==23 and dt==1./7680 and c>=1
    def pop(k):
        nonlocal at
        row=x[at:at+k];at+=k;return row
    mass=pop(n*n).reshape(n,n);jacobian=pop(n*m).reshape(m,n)
    assert np.array_equal(mass,mass.T) and min(np.linalg.eigvalsh(mass))>0
    v0,v1,acc,smooth,actual=pop(5*n).reshape(5,n)
    forces,impedance,reference=pop(3*m).reshape(3,m)
    table=pop(5*c).reshape(c,5);assert at==len(x)
    idx=table[:,0].astype(int);assert (idx>=0).all() and (idx+2<m).all()
    gap=table[:,1];is_thread=table[:,2]==1.;kg=table[:,3];mu=table[:,4]
    force=forces[idx]*.001;K=np.where(is_thread,8.e7,1.5e8)
    damp=.70*np.sqrt(K*kg);scale=np.where(is_thread,12.,32.)
    assert min(force)>=0. and np.allclose(impedance[idx],dt*(K*dt+damp)/scale,rtol=1.e-10,atol=1.e-11)
    # M uses kg, mm and s. All active contacts are included, not just the thread.
    computed=jacobian.T@forces
    err=float(np.max(abs(computed-actual)))
    assert np.allclose(computed,actual,rtol=1.e-10,atol=2.e-7)
    replay=np.linalg.solve(mass,smooth+computed)
    via_acc=jacobian[idx]@(v0+acc*dt)
    endpoint=jacobian[idx]@(v0+replay*dt)
    observed=jacobian[idx]@v1
    # The unactuated connector is on its own mass block. Arm/hand motor
    # damping is handled by implicitfast, outside these normal rows.
    assert np.max(abs(endpoint-observed))<2.e-6
    def law(v):return np.maximum(0.,-K*(gap+v*dt)-damp*(v+np.maximum(0.,gap)/dt))*.001/scale
    loss=np.linalg.norm(law(endpoint)-force,ord=1)
    observed_loss=np.linalg.norm(law(observed)-force,ord=1)
    assert abs(observed_loss-q['L1_N'])<1.e-8
    assert abs(observed_loss-loss)<5.e-6
    cone=np.hypot(forces[idx+1],forces[idx+2])*.001-mu*force
    assert np.max(cone)<1.e-8
    return dict(normal_rows=c,all_constraints=m,transpose_max_error_native=err,
        normal_speed_error_mm_s=float(np.max(abs(endpoint-observed))),
        acc_vs_momentum_max_mm_s=float(np.max(abs(endpoint-via_acc))),
        before_integration_l1_N=float(np.linalg.norm(law(via_acc)-force,ord=1)),
        after_integration_l1_N=float(observed_loss),force_replay_l1_N=float(loss))
def matrix_test(path,report):
    with path.open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==report['matrix_sha']
    with np.load(path,allow_pickle=False) as data:
        assert set(data.files)=={'before','after'}
        a,b=data['before'],data['after'];n,m=map(int,a[1:3])
        assert np.array_equal(a[:4+n*n+n*m+n],b[:4+n*n+n*m+n])
        out={k:one(data[k],next(u for u in report['configurations']if not u['method'] and u['polished']==(k=='after')))
             for k in ('before','after')}
        return out
if __name__=='__main__':
    if not __debug__:raise SystemExit('Use Python without -O')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',nargs='?',type=Path,default=Path(__file__).resolve().parents[1]/'验证/平衡/单步')
    files=sorted(p.parse_args().directory.glob('*.npz'));assert files
    for f in files:
        report=json.loads(f.with_suffix('.json').read_text());d=matrix_test(f,report)
        print(f.stem,*[d[k]['force_replay_l1_N']for k in ('before','after')])
