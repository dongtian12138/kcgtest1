"""Exact reproducible late-wrist trials. No aperture, depth or case IDs are
passed to the controller. References are read only after the simulation.
The extra two vectors of the two-packet filter are serialized as well.
"""
from 瞬态对照 import *
from 近邻复原 import prepare
version='P56';tag='C_L01'
folder=D/version/'抵肩窗口'
reports=O/version/'抵肩窗口'
def compile_one(mode):
    source=lib(version,mode)
    base=source.parent
    m=cmodel(version)
    src=(base/'transient.cpp').read_text()
    want=read(base/'构建.json')
    assert want['observer']==sha(base/'transient.cpp')and want['lib']==sha(source)
    tail='            a2.values(m,COL);'
    if 'prior_delta{}'in src:
        src=once(src,tail,'''            a2.fields(prior_delta,bridge_delta);
'''+tail)
    src=once(src,'            if(j==at && i+1==std::stoi(std::getenv("REVIEW_TO")))return;',
             '            if(j==at && i+1==std::stoi(std::getenv("REVIEW_TO")))return;')
    where=folder/'库'/mode;where.mkdir(parents=True,exist_ok=True);f=m/'finish'
    sdk=Path(mj.__file__).resolve().parent
    c=where/'drive.cpp';so=where/'force.so'
    with (where/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not so.exists():
            c.write_text(src)
            sp.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-fno-gnu-unique','-Wl,-Bsymbolic','-I'+str(base),
                  '-I'+str(D/version/'短测库'/mode),'-I'+str(f),'-O3','-ffp-contract=off','-I'+str(sdk/'include'),'-I'+str(m/'physics'),
                  '-I'+str(m/'control'),c,sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),*flags(f),'-o',so],check=True)
        assert c.read_text()==src
        reg=dict(observer=sha(c),lib=sha(so),driver=want['assembly']['program'])
        if 'optics'in want['assembly']:reg['optics']=want['assembly']['optics']
        if not(where/'build.json').exists():write(where/'build.json',reg)
        assert read(where/'build.json')==reg
    return so

def entry(which):
    assert which in ('near','original')
    if which=='near':
        root=prepare()[2];old=D/version/'邻握/slip_damper_15360_75264/记录'
    else:
        root=paths(version,tag)[0];old=D/version/'瞬态/C_L01_193/slip_damper_15360_142080/记录'
    assert read(old/'run.json')['warnings']==[]
    return root,old
def run(which,method,offset=0,limit=193):
    assert offset>=0 and limit>=193
    key=Path(which)/f'{method}_{offset}_{limit}'
    root,old=entry(which);x=folder/key;d=x/'记录';mark=reports/key.with_suffix('.json')
    pair=Path(which)/'slip_damper_0_193';seed=folder/pair/'记录/trace.csv'
    if not offset:assert method=='slip_damper' and limit==193
    else:
        head=read(reports/pair.with_suffix('.json'))
        assert head['equal']
        for suffix in ('','.ctrl','.run'):
            f=Path(str(seed)+f'.dynamic_{offset}'+suffix);assert head['state'][f.name]==sha(f)
        if method!='slip_damper':
            assert read(reports/which/f'slip_damper_{offset}_193.json')['equal']
        old=seed.parent
    safety(D,306)
    so=compile_one(method);d.mkdir(parents=True)
    os.environ.update(LOCAL_DIAGNOSTIC_OFFSET=str(offset),LOCAL_DIAGNOSTIC_LAG='0',LOCAL_DIAGNOSTIC_SEED=str(seed),
           J35_LAST_SLICE=str(limit),J35_SLICE='0',REVIEW_TO='999999')
    meta=dict(research=True,scored=False,program=read(so.parent/'build.json'),which=which,offset=offset,end=limit,origin=sha(root/'finish/trajectory.csv.at_193'),script=sha(Path(__file__)))
    write(x/'登记.json',meta)
    print('resumed',which,method,offset,limit,flush=True)
    call(cmodel(version),root,d,193,so)
    traces={}
    for k,w,stride in sources:
        from 起扣复现 import pilot
        original=pilot(version,old/k,w)
        A=original[offset//stride:];B=raw(d/k,w)[(15360 if not offset else 0)//stride:]
        L=min(len(A),len(B))
        dif=np.flatnonzero((A[:L].view('u8')!=B[:L].view('u8')).any(1))
        n=int(dif[0])if len(dif)else L
        traces[k]=dict(n=n,expected=len(A),actual=len(B),raw=sha(d/k),peer=hashlib.sha256(memoryview(original)).hexdigest())
    equal=all(x['n']==x['expected']==x['actual']for x in traces.values())
    h=raw(d/'thread.f64',18);b=raw(d/'2.f64',22);s=raw(d/'trace.csv.guard',78)
    assert len(h)==len(b) and len(s)>0
    rows=lines(d/'trace.csv.forces');votes=lines(d/'trace.csv.regrasp')
    hold=bool(rows and int(rows[-1]['index'])==-1 and int(rows[-1]['steps'])==23040 and
              any(int(y['release'])for y in votes)and (h[-23040:,9:11]>0.).all() and
              (h[-23040:,13]==128).all() and (h[-23040:,14]>0).all() and not b[-23040:,[4,10,16,9,15,21]].any())
    rec=dict(graded=False,record=sha(x/'登记.json'),state={f.name:sha(f)for f in d.glob('trace.csv.dynamic_*')},
        streams=traces,equal=equal,peaks=b[:,[19,13,7]].max(0).tolist(),force_peak=h[:,10].max(),end_mm=h[-1,16],
        tip=lines(d/'trace.csv.events'),active_min=int(h[:,13].min()),motion=read(d/'run.json')['decision'],
        risk=s[:,58:61].max(0)[::-1].tolist(),steps=len(h),hold=hold,release=votes,test=lines(d/'trace.csv.qualification'))
    write(mark,rec);print('match',equal,[z['n']for z in traces.values()],len(h),np.round(rec['peaks'],3),len(rec['tip']),round(rec['end_mm'],6),round(rec['force_peak'],4),'held',hold,flush=True)
    if method=='slip_damper':assert equal
if __name__=='__main__':assert __debug__;run(*sys.argv[1:3],*map(int,sys.argv[3:]))
