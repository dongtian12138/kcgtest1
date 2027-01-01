"""Independent high-rate inspection, never used for actuation or grade.
Keep three definitions in physical digit order and compare at identical
samples. The highest normal sum need not coincide with the highest norm."""
from 进度 import *
from 封存 import sample
from 手册量程 import longest

def window(q,n):
    x=np.cumsum(np.r_[0.,q])
    y=(x[n:]-x[:-n])/n
    k=int(np.argmax(y))
    return float(y[k]),k
def examine(v,t):
    p,g,o=paths(v,t);r=read(o/'指力口径.json');z=read(o/'整程.json')
    assert r['meter']==sha(cmodel(v)/'physics/digit_meter.hpp')
    assert r['order']==['F1','F2','F3'] and r['physical_steps']==z['steps']
    phases=[a for a in lines(p/'finish/trajectory.csv.forces') if int(a['index'])>=0]
    upper=np.cumsum([int(a['steps'])for a in phases])
    features={'normal':0,'point':2,'resultant':3}
    stages=[]
    for i,part in enumerate(('transfer','entry','finish')):
        a=sample(v,t,'监测/'+str(i)+'.f64',22)
        raw=r['channels'][part];hz=int(raw['rate_Hz'])
        assert hashlib.sha256(memoryview(a)).hexdigest()==raw['digest']and len(a)==raw['steps']
        assert np.all(np.abs(a[:,1]*hz-1.)<1.e-8)
        if i==2:assert len(a)==upper[-1]
        def locate(k):
            u=dict(step=int(k),clock_s=float(a[k,0]))
            if i==2:
                y=phases[np.searchsorted(upper,k,side='right')]
                u.update(j=int(y['index']),mode=int(y['act']),elapsed_s=u['clock_s']-float(y['t0']))
            return u
        digits=[]
        for digit in (1,2,3):
            col=16-6*(digit-1)
            n=a[:,col];w=a[:,col+2]
            assert np.all(n>=w)and np.all(w>=0.)
            digit_row={}
            for kind,off in features.items():
                x=np.ascontiguousarray(a[:,col+off])
                k=int(x.argmax())
                sync={h:float(a[k,col+u])for h,u in features.items()}
                single=sync['point']
                # At most 'point' per loaded point. This gives a lower
                # bound, not the number of independent physical pads.
                contacts=int(math.ceil((sync['normal']-1.e-9)/single)) if single else 0
                avg,s=window(x,round(.100*hz))
                digit_row[kind]=dict(at=locate(k),simultaneous_N=sync,
                    lower_bound_loaded_points=contacts,grip_ring_normal_N=float(a[k,col+1]),
                    max_mean100_N=avg,mean100_from=locate(s),sum_above30_ms=1000.*np.count_nonzero(x>30.)/hz,
                    longest_above30_ms=1000.*longest(x>30.,hz))
            digits.append(digit_row)
        stages.append(dict(part=part,hz=hz,digits=digits))
        del a
    for key in features:
        all_hi=[max(s['digits'][d][key]['simultaneous_N'][key]for s in stages) for d in range(3)]
        assert np.allclose(all_hi,r['maximum_N'][key],rtol=0,atol=1.e-9)
    doc=dict(v=v,t=t,scored=False,feedback=False,source=sha(o/'指力口径.json'),
          input=sha(o/'登记.json'),reader=sha(Path(__file__)),order=r['order'],segments=stages)
    write(o/'三类峰值同刻.json',doc)
    for key in features:
        h,d,it=max(((x[key]['simultaneous_N'][key],d+1,x[key]) for s in stages for d,x in enumerate(s['digits'])),key=lambda x:x[0])
        print(v,t,key,d,round(h,4),it['at'].get('j'),np.round(list(it['simultaneous_N'].values()),3),round(it['max_mean100_N'],3),round(it['longest_above30_ms'],2))
if __name__=='__main__':
    assert __debug__
    for item in sys.argv[1:]:examine(*item.split('/'))
