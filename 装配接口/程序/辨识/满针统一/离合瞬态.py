"""Is a maximum adjacent to an isolated zero sample? Post-hoc only.
No numerical filtering, interpolation, cap change or re-scoring."""
from 进度 import *
from 封存 import sample
def measure(v,t):
    p,m,o=paths(v,t);z=read(o/'整程.json');r=read(o/'指力口径.json')
    assert r['order']==['F1','F2','F3'] and z['record']==sha(p/'result.json')
    a=sample(v,t,'监测/2.f64',22)
    assert hashlib.sha256(memoryview(a)).hexdigest()==r['channels']['finish']['digest']
    phases=[h for h in lines(p/'finish/trajectory.csv.forces') if int(h['index'])>=0]
    ends=np.cumsum([int(h['steps'])for h in phases])
    assert ends[-1]==len(a) and np.max(np.abs(a[:,1]*7680.-1.))<1.e-8
    info={}
    for kind,offset in [('normal',0),('point',2),('resultant',3)]:
        b=np.array(a[:,[16+offset,10+offset,4+offset]])
        i,j=map(int,np.unravel_index(np.argmax(b),b.shape))
        x=16-6*j;phase=phases[np.searchsorted(ends,i,side='right')]
        # A zero might be a real break of contact, a numerical change of
        # active faces or an unresolved gap. Do not assign that cause here.
        assert i>=32 and i+32<len(a)
        step=a[i-2:i+2,x]
        recent=bool(step[0]>0. and step[1]==0. and step[2]>0. and step[3]>0.)
        record=a[i-4:i+5,x:x+5]
        info[kind]=dict(step=i,instant_s=float(a[i,0]),order=j+1,j=int(phase['index']),mode=int(phase['act']),
          maximum_N=float(b[i,j]),preceded_by_one_zero=recent,previous_N=float(step[1]),before_previous_N=float(step[0]),
          centered_32step_N=float(np.mean(b[i-16:i+16,j])),samples=record.tolist())
        if r['phase'][kind][j]=='finish':
            assert abs(b[i,j]-r['maximum_N'][kind][j])<1.e-7
    return dict(v=v,t=t,approved3=z['short_verified'],input=sha(o/'整程.json'),force=sha(o/'指力口径.json'),metrics=info)
if __name__=='__main__':
    assert __debug__
    target=sys.argv[1];refs=sys.argv[2:]
    assert len(set(refs))==len(refs) and all(k.startswith('P') and '/' in k for k in refs)
    runs=[]
    for x in refs:
        h=measure(*x.split('/'));runs.append(h)
        print(x,[(z['j'],z['order'],round(z['maximum_N'],2),int(z['preceded_by_one_zero']))for z in h['metrics'].values()],flush=True)
    y={k:sum(x['metrics'][k]['preceded_by_one_zero'] for x in runs)for k in ('normal','point','resultant')}
    print(len(runs),y)
    write(O/target/'法向峰前后.json',dict(scored=False,from_tray_only=True,same_version=False,
          method=sha(Path(__file__)),offsets=list(range(-4,5)),units=['normal_N','ring_N','single_point_normal_N','resultant_N','ring_Nmm'],
          hz=7680,scope='finish_only',n=len(runs),preceded_by_one_zero=y,rows=runs))
