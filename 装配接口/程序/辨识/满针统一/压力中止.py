"""Reproduce an actual numerical stop. A diagnostic-only inner solve can
continue the iteration of its first unresolved step; no time, contact
properties, geometry, or acceptance tolerance is changed. Cannot score.
"""
from 瞬态对照 import *
v='P58';t='C_L03';j=193;name='continuous_drive';home=D/v/'迭代复核'
base=D/v/'跨抓'/name/'C_L03_178_55680_213';initial=base/'记录'
out=O/v/'压力中止'
def load_branch():
    u,g,o=paths(v,t)
    prev=read(base/'登记.json')
    stage=read(initial/'run.json')
    assert prev['method']==name and prev['scored']==False and stage['code']==-1
    assert stage['decision']=='S5 pressure iteration did not converge'
    prev0=O/v/'瞬态/C_L03_178/continuous_drive_55680_182400.json'
    assert prev['source']==sha(prev0)
    assert sha(D/v/'局部仪表'/name/'transient.so')==prev['binary']
    root=home/t
    for key in ['input.json','harness.json','wire_contact.json','start/live.mjb','start/arm.mjb','start/carry.npz',
               'pickup/prefix.json','pickup/depth.npz','finish/request.json','orbit.json','finish/trajectory.csv.at_193']:
        new=root/key;new.parent.mkdir(parents=True,exist_ok=True)
        prior=initial/'trace.csv.at_193' if key.endswith('at_193')else u/key
        if not new.exists():new.symlink_to(prior)
        assert prior.resolve()==new.resolve()
    events=lines(initial/'trace.csv.forces');begin=sum(int(r['steps'])for r in events if int(r['index'])>=0)
    assert int(events[-1]['index'])+1==j
    n=len(raw(initial/'thread.f64',18))-begin
    assert n==18570
    return root,begin,n

def library(variant):
    # Build an isolated diagnostic binary that captures the pressure
    # residual and its fixed-point increments. No other program can use it.
    ref=D/v/'短测库'/name;m=cmodel(v);f=m/'finish';p=m/'physics'
    dst=home/variant;dst.mkdir(parents=True,exist_ok=True)
    src=D/v/'局部仪表'/name/'transient.cpp'
    assert sha(src)==read(src.parent/'构建.json')['observer']
    s=src.read_text()
    head=(p/'coupling.hpp').read_text()
    if variant=='stock':return src.parent/'transient.so'
    assert variant in ('inspect','long','tight','tighter','damped','polish','polish2')
    head=once(head,'            last_iterations=iter+1;last_miss_N=sum;',r'''            if(iter>=64){
                static FILE* trace=std::fopen(std::getenv("PRESSURE_MONITOR"),"w");
                if(!trace)throw std::runtime_error("pressure monitor");
                std::fprintf(trace,"%.15g,%d,%.17g,%.17g,%.17g\n",d->time,iter+1,sum,d->qacc[m->nv-1],d->qacc[m->nv-2]);
                if(iter>=635)std::fflush(trace);
            }
            last_iterations=iter+1;last_miss_N=sum;''')
    if variant!='inspect':head=once(head,'constexpr int max_iter=640;','constexpr int max_iter=4096;')
    # Resolve a failed pressure step to the SAME or stricter precision.
    # The original MuJoCo model remains untouched. Every change below is
    # local to the correction step after all original iterations failed.
    if variant in ('tight','tighter'):
        tol='1.e-13' if variant=='tight' else '1.e-15'
        key='            mj_fwdConstraint(m,d);\n            mj_mulJacVec(m,d,jac_acc.data(),d->qacc);'
        repl=("\n".join(['            if(iter<640)mj_fwdConstraint(m,d);','            else{',
          '                mjModel local=*m;',
          '                local.opt.iterations=160;',
          '                local.opt.tolerance='+tol+';',
          '                local.opt.ls_tolerance=.001;',
          '                mj_fwdConstraint(&local,d);',
          '            }','            mj_mulJacVec(m,d,jac_acc.data(),d->qacc);']))
        head=once(head,key,repl)
    if variant in ('polish','polish2'):
        key='            mj_fwdConstraint(m,d);\n            mj_mulJacVec(m,d,jac_acc.data(),d->qacc);'
        head=once(head,key,'''            mj_fwdConstraint(m,d);
            if(iter>=640){
                static thread_local FreeBearingBalance review;
                review.m=m; review.d=d; review.first=thrust;
                review.elastic_start=elastic_start;
                review.balance();
            }
            mj_mulJacVec(m,d,jac_acc.data(),d->qacc);''')
        if variant=='polish2':
            head=once(head,'constexpr double tol=1.e-6;', 'constexpr double tol=1.e-8;')
            head=once(head,'if(sum<1.e-5)return;','if(sum<(iter<640?1.e-5:1.e-7))return;')
    if variant=='damped':
        head=once(head,'delta*(iter<240 ? .5 : .20)','delta*(iter<240 ? .5 : (iter<640?.20:.05))')
    with (dst/'lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for path in ['contact.hpp','transit.cpp']:
            if not(dst/path).exists():shutil.copyfile(p/path,dst/path)
            assert sha(p/path)==sha(dst/path)
        sdk=Path(mj.__file__).resolve().parent
        target=dst/'instrument.so';c=dst/'trajectory.cpp';h=dst/'coupling.hpp'
        if not target.exists():
            c.write_text(s);h.write_text(head)
            sp.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-fno-gnu-unique','-Wl,-Bsymbolic',
               '-I'+str(dst),'-I'+str(ref),'-I'+str(f),'-O3','-ffp-contract=off','-I'+str(sdk/'include'),
               '-I'+str(p),'-I'+str(m/'control'),c,sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),*flags(f),'-o',target],check=True)
        assert c.read_text()==s and h.read_text()==head
        meta=dict(head=sha(h),original=sha(p/'coupling.hpp'),driver=sha(c),library=sha(target),controller=sha(ref/'slice.cpp'))
        if not(dst/'build.json').exists():write(dst/'build.json',meta)
        assert read(dst/'build.json')==meta
    return target
def run(variant):
    safety(D,305)
    pos,begin,n=load_branch()
    # Skip only to a snapshot whose entire lead-in matched the comparator.
    offset=0 if variant=='inspect' else 17280
    so=library(variant);d=home/variant/'记录';d.mkdir(exist_ok=False)
    seed=home/'inspect/记录/trace.csv'
    if offset:
        audit=read(out/'inspect.json')
        assert audit['same'] and audit['old_n']==n
        for s in ('','.run','.ctrl'):
            a=Path(str(seed)+f'.dynamic_{offset}'+s)
            assert sha(a)==audit['stations'][a.name]
    os.environ.update(J35_LAST_SLICE=str(j),J35_SLICE='0',LOCAL_DIAGNOSTIC_OFFSET=str(offset),
       LOCAL_DIAGNOSTIC_LAG='0',LOCAL_DIAGNOSTIC_SEED=str(seed),REVIEW_TO=str(n+1),PRESSURE_MONITOR=str(d/'iteration.csv'))
    write(d.parent/'登记.json',dict(graded=False,variant=variant,origin=sha(base/'登记.json'),program=sha(so),
           code=sha(Path(__file__)),initial=sha(pos/'finish/trajectory.csv.at_193'),n=n,offset=offset))
    print('isolated',variant,'compare',n,'start',offset,flush=True)
    call(cmodel(v),pos,d,j,so)
    stage=read(d/'run.json');solved=stage['code']==0;count=len(raw(d/'thread.f64',18))
    stats={}
    for k,w,stride in sources:
        prior=raw(initial/k,w)
        start=begin if stride==1 else int(np.flatnonzero(prior[:,1]==j)[0])
        old=prior[start+offset//stride:];new=raw(d/k,w)
        shared=min(len(old),len(new));dif=np.flatnonzero((old[:shared].view('u8')!=new[:shared].view('u8')).any(1))
        stats[k]=dict(same=int(dif[0])if len(dif)else shared,want=len(old),actual=len(new),source=sha(initial/k),new=sha(d/k))
    same=all(i['same']==i['want']for i in stats.values())
    idx={}
    if (d/'iteration.csv').exists():
        a=np.loadtxt(d/'iteration.csv',delimiter=',',ndmin=2)
        if len(a):
            y=a[a[:,0]==a[-1,0]]
            idx=dict(at=y[0,0],worst=float(y[:,2].max()),last=y[-1,2],step=int(y[-1,1]),
                residuals=[[int(i),s]for i,s in y[:,1:3]if int(i)in (65,240,320,480,640,768,1024,2048,4096)],
                file=sha(d/'iteration.csv'))
    doc=dict(scored=False,registration=sha(d.parent/'登记.json'),same=same,old_n=n,offset=offset,new_n=count,
          measured=stats,solved=solved,reason=stage['decision'],residual=idx,
          stations={f.name:sha(f)for f in d.glob('trace.csv.dynamic_*')})
    write(out/(variant+'.json'),doc)
    print('match',same,[(k,z['same'],z['want'])for k,z in stats.items()],flush=True)
    print('new',count,solved,stage['decision'],idx,flush=True)
    assert same
    if variant=='inspect':assert not solved and idx['step']==640
if __name__=='__main__':
    assert __debug__;run(sys.argv[1])
