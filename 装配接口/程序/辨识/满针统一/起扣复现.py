"""Check a freshly integrated trial against its individual early experiment.
For the registered light-load transition, also check every integration step
up to the activation point against the predecessor that furnished the state.
These tests are never allowed to fill in missing parts of a trajectory.
"""
from 进度 import *
from 短段复用 import unpack as restore_stream
def pilot(pv,path,width):
    if path.exists():return raw(path,width)
    from 封存 import archive,io
    ref=read(D/pv/'试段存储/清单.json')[path.relative_to(D/pv).as_posix()]
    out=io.BytesIO()
    restore_stream(ref,out)
    return np.frombuffer(out.getbuffer(),dtype='<f8').reshape(-1,width)
def verify(v,t,pv,m,j,last,preview=False):
    p,g,o=paths(v,t);u,a,f=paths(pv,t)
    x=f'{t}_{j}_{last}'
    h=D/pv/'试段'/m/x/'记录'
    receipt=O/pv/'试段'/m/(x+'.json')
    r=read(receipt);z=read(o/'登记.json')
    assert not r['score'] and z['from_tray'] and z['controller']==r['plan']['program']['program']
    assert z['controller']==sha(cmodel(v)/'finish/continuous.cpp')
    assert z['guard']==sha(cmodel(v)/'control/load_guard.hpp')==r['plan']['program'].get('regulator',sha(cmodel(pv)/'control/load_guard.hpp'))
    rank=read(f/'登记.json')
    for k in ['case','lab','quality','scene','motion','recipe']:assert rank[k]==z[k],k
    assert (p/'finish'/f'trajectory.csv.at_{j}').is_file()
    assert r['plan']['inputs'][f'finish/trajectory.csv.at_{j}']==sha(u/'finish'/f'trajectory.csv.at_{j}')
    assert r['inputs']==sha(h.parent/'登记.json')
    rows=lines(p/'finish/trajectory.csv.forces')
    n=sum(int(k['steps'])for k in rows if 0<=int(k['index'])<j)
    available=sum(int(k['steps'])for k in rows if j<=int(k['index'])<=last)
    assert n==r['plan']['pre_steps'] and available==r['count']
    matches={}
    for k,label,width,stride in [('2.f64','',22,1),('thread.f64','m2_steps.f64',18,1),('trace.csv.guard','trajectory.csv.guard',78,32),
                    ('trace.csv.sensing','trajectory.csv.sensing',14,32),('trace.csv.poses','trajectory.csv.poses',31,1),
                    ('trace.csv.mesh','trajectory.csv.mesh',4,1)]:
        f1=a/k if not label else u/'finish'/label
        f2=g/k if not label else p/'finish'/label
        if f1.is_file():A=raw(f1,width)
        else:
            from 封存 import sample
            A=sample(pv,t,("主试/finish/"+label) if label else "监测/"+k,width)
        X=raw(f2,width);B=pilot(pv,h/k,width)
        marker=n//stride
        assert len(B)==(n+available)//stride-marker and len(X)>=marker+len(B)
        trial=hashlib.sha256(memoryview(B)).hexdigest()
        assert trial==r['streams'][k]['sha']
        assert np.array_equal(A[:marker].view('u8'),X[:marker].view('u8')),k
        assert np.array_equal(X[marker:marker+len(B)].view('u8'),B.view('u8')),k
        matches[k]=dict(original=marker,experiment=len(B),
              prior_sha=hashlib.sha256(memoryview(A[:marker])).hexdigest(),trial_sha=trial)
    print(v,t,'previous',n,'candidate',available,'exact',len(matches))
    if not preview:
        assert sha(p/'manifest.json')==read(o/'实际装载.json')['manifest']
        write(o/'早段同轨核对.json',dict(version=v,t=t,trial=sha(p/'manifest.json'),code=sha(Path(__file__)),action=[j,last],
            reference=sha(receipt),pre=sha(f/'登记.json'),trajectory=sha(o/'登记.json'),prior_steps=n,test_steps=available,
            components=matches,used_in_control=False))
if __name__=='__main__':
    assert __debug__
    verify(*sys.argv[1:5],*map(int,sys.argv[5:7]),preview='preview'in sys.argv)
