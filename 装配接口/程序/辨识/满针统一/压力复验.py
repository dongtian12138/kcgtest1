"""Check a numerical recovery on a bounded interval. Convergence is
independent from every manipulation criterion. Changes to the published
plant and controller are forbidden here. Keep a local, auditable patch.
"""
from 压力中止 import *
def patch():
    # Textual operator-only patch, opt-in for a separate research copy.
    f=cmodel(v)/'physics/coupling.hpp'
    text=f.read_text()
    new=once(text,'constexpr int max_iter=640;','constexpr int max_iter=4096;')
    k='            mj_fwdConstraint(m,d);\n            mj_mulJacVec(m,d,jac_acc.data(),d->qacc);'
    new=once(new,k,'''            mj_fwdConstraint(m,d);
            if(iter>=640){
                static thread_local FreeBearingBalance review;
                review.m=m; review.d=d; review.first=thrust;
                review.elastic_start=elastic_start;
                review.balance();
            }
            mj_mulJacVec(m,d,jac_acc.data(),d->qacc);''')
    g=home/'polish/coupling.hpp'
    src=g.read_text()
    a=src.index('            if(iter>=64){\n                static FILE* trace=')
    b=src.index('            last_iterations=iter+1;',a)
    assert src[:a]+src[b:]==new
    assert sha(f)==spec(v)['original']['physics/coupling.hpp']
    out.mkdir(exist_ok=True,parents=True)
    dst=out/'pressure.patch'
    dst.write_text(''.join(difflib.unified_diff(text.splitlines(True),new.splitlines(True),
            fromfile='a/physics/coupling.hpp',tofile='b/physics/coupling.hpp')))
    (out/'.gitattributes').write_text('*.patch -text -whitespace\n')
    return dst
def revisit(which):
    assert which in ('polish','polish2')
    root,begin,n=load_branch()
    offset=17280
    receipt=read(out/(which+'.json'))
    assert receipt['same']and receipt['solved']and receipt['new_n']==n+1-offset
    folder=home/which;d=folder/'复验';so=folder/'instrument.so'
    assert sha(so)==read(folder/'build.json')['library']
    seed=home/'inspect/记录/trace.csv'
    if not d.exists():
        safety(D,305)
        d.mkdir()
        os.environ.update(J35_LAST_SLICE=str(j+5),J35_SLICE='0',LOCAL_DIAGNOSTIC_OFFSET=str(offset),
             LOCAL_DIAGNOSTIC_LAG='0',LOCAL_DIAGNOSTIC_SEED=str(seed),REVIEW_TO=str(999999),PRESSURE_MONITOR=str(d/'iteration.csv'))
        print('unscored after correction',which,flush=True)
        call(cmodel(v),root,d,j,so)
    state=read(d/'run.json')
    checks={}
    for k,w,s in sources:
        old=raw(folder/'记录'/k,w);z=raw(d/k,w)
        assert sha(folder/'记录'/k)==receipt['measured'][k]['new']
        assert np.array_equal(old.view('u8'),z[:len(old)].view('u8'))
        checks[k]=dict(shared=len(old),total=len(z),digest=sha(d/k))
    a=np.loadtxt(d/'iteration.csv',delimiter=',',ndmin=2)
    rows=raw(d/'thread.f64',18);grip=raw(d/'2.f64',22);records=lines(d/'trace.csv.forces')
    count=sum(int(k['steps'])for k in records if int(k['index'])>=0)
    finished=count==len(rows)==len(grip)
    peaks=grip[:,[19,13,7]].max(0).tolist()
    doc=dict(j=j,case=t,continuation=which,source=sha(out/(which+'.json')),program=sha(so),newton_patch=sha(patch()),
          reader=sha(Path(__file__)),matrix=checks,main_score=False,finished=finished,decision=state['decision'],alerts=lines(d/'trace.csv.events'),
          maximum=int(a[:,1].max()),extra_steps=int(len(np.unique(a[a[:,1]>640,0]))),n=len(rows),maxima=peaks,
          end_h=rows[-1,16],shoulder=rows[:,10].max(),min_pairs=int(rows[:,13].min()),action_ledger=sha(d/'trace.csv.forces'))
    write(out/(which+'-接续.json'),doc)
    print(which,'finished',finished,state['decision'],len(rows),np.round(peaks,3),'end',doc['end_h'],'alarms',len(doc['alerts']))
def compare():
    tests=['inspect','long','damped','tight','tighter','polish','polish2']
    samples={k:read(out/(k+'.json'))for k in tests}
    same={}
    for key,w,stride in sources:
        if stride!=1:continue
        a,b=[raw(home/k/'记录'/key,w)for k in tests[-2:]]
        assert np.array_equal(a[:-1].view('u8'),b[:-1].view('u8'))
        same[key]=dict(max_abs_full_record_diff=float(abs(a[-1]-b[-1]).max()))
    y=[raw(home/k/'记录/2.f64',22)[-1]for k in tests[-2:]]
    head=read(out/'inspect.json')
    a0=np.loadtxt(home/'inspect/记录/iteration.csv',delimiter=',',ndmin=2)
    for k,item in samples.items():
        assert item['same']
        q=np.loadtxt(home/k/'记录/iteration.csv',delimiter=',',ndmin=2)
        last=q[q[:,0]==q[-1,0]]
        assert np.array_equal(a0[a0[:,0]==a0[-1,0]],last[:len(a0[a0[:,0]==a0[-1,0]])])
    summary=dict(patch=sha(patch()),published=sha(cmodel(v)/'physics/coupling.hpp'),trials={n:sha(out/(n+'.json'))for n in tests},
        records=same,max_abs_force_N=float(abs(y[0][[19,13,7]]-y[1][[19,13,7]]).max()),grade=False)
    print(summary['records'],summary['max_abs_force_N'])
    write(out/'单步一致性.json',summary)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='check':compare()
    else:revisit(sys.argv[1])
