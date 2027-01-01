"""Verify all old samples and the very first divergent solve.
Diagnostics run only after a physical stop, never substituted for it."""
from 试插平衡 import *
from 起点与独立整程 import diff
def compare(v='P66',t='C_L19'):
    p,g,o=paths(v,t);abort=read(o/'求解中止.json');source=read(p/'pickup/prefix.json')
    assert abort['stage']=='entry' and abort['registered']==sha(o/'登记.json') and not abort['complete']
    cases={}
    N=abort['entry_steps'];A=raw(g/'1.f64',22);assert len(A)==N
    duration=A[-1,0]
    fields=['digits.f32','digits.f32.contact','digits.f32.split','digits.f32.hand','harness.f64','orbit.f64']
    ref=project(v,t,'stock');c0=read(ref/'结束.json');assert c0['state']==abort['message']
    # Isolated trials start at handover; total ledger also includes pickup.
    for k in fields:
        rec=ref/k;prior=p/k
        rows=rec.stat().st_size;shift=prior.stat().st_size-rows
        assert shift>0 and shift%8==0
        assert np.array_equal(np.memmap(prior,'u1','r')[shift:],np.memmap(rec,'u1','r'))
    for name in ['entry.csv','entry.csv.feel','entry.csv.part']:
        assert sha(ref/'start'/name)==sha(p/'start'/name)
    key=np.loadtxt(ref/'pressure.csv',delimiter=',',ndmin=2)
    original=key[key[:,0]==duration,:]
    assert original[-1,1]==640 and original[-1,2]>=1.e-5
    for kind in ('stock','long','polish','tight_tail','strict'):
        d=project(v,t,kind)
        if not(d/'结束.json').exists():continue
        end=read(d/'结束.json');reg=read(d/'登记.json')
        assert not reg['scored'] and reg['start']==sha(p/'pickup/state.npz') and reg['input']==sha(p/'input.json')
        assert end['registration']==sha(d/'登记.json')and reg['build']==sha(d/'单元/构建.json')
        assert (d/'单元/physics/coupling.hpp').read_text()==apply_solver((cmodel(v)/'physics/coupling.hpp').read_text(),kind,True)
        B=raw(d/'meter/1.f64',22);same=diff(A,B);unchanged=kind!='strict'
        signatures={}
        if unchanged:
            assert same==N,(kind,N,same)
            if end['state']==abort['message']:assert len(B)==N
            for k in fields:
                a,b=ref/k,d/k
                old=np.memmap(a,'u1','r');q=np.memmap(b,'u1','r')
                assert np.array_equal(old,q[:len(old)]),(kind,k)
                signatures[k]=dict(rows_or_bytes=len(old),prefix=sha(a))
        C=np.loadtxt(d/'pressure.csv',delimiter=',',ndmin=2) if (d/'pressure.csv').stat().st_size else np.empty((0,8))
        r=C[C[:,0]==duration]
        brief=dict(start=reg['start'],unsuccessful=end['state']!='DEPTH',diagnostic=sha(d/'结束.json'),
            log_sha=sha(d/'pressure.csv'),binary=reg['program'],status=end['state'],early_same=same==N,
            exact_early_rows=same,force_sha=sha(d/'meter/1.f64'),recorded_rows=len(B),channels=signatures,
            same_step=False)
        if unchanged:
            assert np.array_equal(original,r[:len(original)])
            seen=C[C[:,1]==640]
            failed=seen[seen[:,2]>=1.e-5]
            brief.update(same_step=True,trace_64_to_640=hashlib.sha256(original.tobytes()).hexdigest(),
               counts_over_cap=len(failed),outer_iter=int(r[-1,1]),residual640_N=r[len(original)-1,2],
               residual_last_N=r[-1,2],force_at_next_step=None if len(B)<=N else B[N,[19,13,7]].tolist())
            if len(B)>N:
                assert r[-1,2]<1.e-5
                brief['one_step']=dict(next_frame=B[N].tolist(),qdd_ring=r[-1,3],qdd_play=r[-1,4])
                # A later successful entry may have required more than
                # one refinement. Verify every post-limit solve separately.
                if end['state']=='DEPTH':
                    for at in failed[:,0]:
                        z=C[C[:,0]==at][-1];assert z[2]<(1.e-7 if kind=='tight_tail'else 1.e-5)
        if end['state']=='DEPTH':
            h=read(d/'start/start.json')
            brief['last_depth_mm']=h['log']['end_depth'];brief['entry_exit']=sha(d/'start/carry.npz')
        print(kind,end['state'],same,len(B),brief.get('outer_iter'),brief.get('residual_last_N'),brief.get('last_depth_mm'))
        cases[kind]=brief
    report=dict(code=sha(Path(__file__)),origin=sha(o/'求解中止.json'),native=abort['message'],N=N,
      failure_clock_s=duration,previous=sha(g/'1.f64'),physical_case_sha=sha(p/'input.json'),
      solver_logic=sha(HERE/'试插平衡.py'),runs=cases,diagnostic_only=True)
    if all(k in cases and cases[k].get('one_step')for k in ('polish','tight_tail')):
        x,y=[np.array(cases[k]['one_step']['next_frame'])for k in ('polish','tight_tail')]
        assert x[0]==y[0] and np.isfinite([x,y]).all()
        report['tolerance_sensitivity']=dict(t=x[0],digit_difference_N=abs(x-y)[[19,13,7]].tolist(),
             maximum_difference_N=float(abs(x-y)[[19,13,7]].max()),rotation_rad=abs(x[3]-y[3]),play_mm=abs(x[2]-y[2]))
        print('delta',report['tolerance_sensitivity'])
    write(o/'试插求解对照.json',report)
if __name__=='__main__':assert __debug__;compare()
