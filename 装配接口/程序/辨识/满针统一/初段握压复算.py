"""Offline comparison of equal actions including every opening, rewind
and subsequent regrasp. Never splice the two independent action origins."""
from 进度 import *
from 试段 import points,control
from 持握 import change_pinch
from 接触扇区 import get
from 封存 import reference_rows
from 手册量程 import source
def describe(force,threads,rows,nom):
    assert len(force)==len(threads)==sum(int(z['steps'])for z in rows)
    assert np.max(abs(np.diff(force[:,0])-1./7680))<1e-8
    assert np.isfinite(force).all()and np.isfinite(threads).all()
    def moment(a):
        x=a[:,[19,13,7]]
        w=np.cumsum(np.vstack([np.zeros((1,3)),x]),axis=0)
        return dict(peak_N=x.max(0).tolist(),max_mean100_N=((w[768:]-w[:-768])/768).max(0).tolist(),
           mean_N=x.mean(0).tolist(),above_reference_s=((x>nom).sum(0)/7680).tolist(),
           above30_s=((x>30).sum(0)/7680).tolist())
    k=0;turns=[]
    for z in rows:
        n=int(z['steps']);w=force[k:k+n];k+=n
        if int(z['act'])==6:
            turns.append(dict(index=int(z['index']),spin_deg=math.degrees(float(z['spin1'])-float(z['spin0'])),
                         progress_mm=float(z['depth1'])-float(z['depth0']),force=moment(w)))
    return dict(steps=k,seconds=k/7680,force=moment(force),fixture=int((force[:,[21,15,9]]>0).any(1).sum()),turns=turns,
       net_mm=float(rows[-1]['depth1'])-float(rows[0]['depth0']),body_mm=float(rows[-1]['depth1']),
       net_degrees=math.degrees(float(rows[-1]['spin1'])-float(rows[0]['spin0'])),
       loaded_pairs=int(threads[-1,13]),receipt=hashlib.sha256(force).hexdigest())
def check(v,t,mode,j,last):
    p,g,o=paths(v,t);folder,d,r=points(v,t,j,last,mode)
    rec=read(r);s=read(folder/'登记.json')
    assert s['scored']==rec['score']==s['from_tray']==False and s==rec['plan']
    assert sha(folder/'登记.json')==read(d/'receipt.json')['registration']==rec['inputs']
    assert sha(p/f'finish/trajectory.csv.at_{j}')==s['inputs'][f'finish/trajectory.csv.at_{j}']
    exact=control(v,'exact');current=control(v,mode)
    assert hashlib.sha256(current.encode()).hexdigest()==s['program']['program']
    if mode=='cone_preview':
        from 随载握压 import plan
        from 受载换相 import return_control
        assert plan(exact)==current and return_control(exact,'support_effort')==control('P70','exact')
        changes=['control/load_guard.hpp','finish/continuous.cpp']
    else:
        assert current==exact;changes=['control/load_guard.hpp']
    h=(cmodel(v)/'control/load_guard.hpp').read_text()
    assert not any(int(row['release'])for row in lines(d/'trace.csv.regrasp'))
    assert s['program']['regulator']==hashlib.sha256(change_pinch(mode,h).encode()).hexdigest()
    data=lines(p/'finish/trajectory.csv.forces')
    before=sum(int(a['steps'])for a in data if 0<=int(a['index'])<j)
    assert s['pre_steps']==before
    a=[z for z in data if j<=int(z['index'])<=last]
    b=[z for z in lines(d/'trace.csv.forces')if j<=int(z['index'])<=last]
    assert [x['index']for x in a]==[x['index']for x in b] and int(b[-1]['index'])==last
    n=sum(int(x['steps'])for x in a)
    X=reference_rows(v,t,g/'2.f64',22,before,before+n)
    Y=reference_rows(v,t,p/'finish/m2_steps.f64',18,before,before+n)
    Z=get(v,d/'2.f64',22);T=get(v,d/'thread.f64',18)
    assert np.array_equal(X[0],Z[0])and np.array_equal(Y[0],T[0])
    src=source()
    results=[describe(x,y,z,src['nominal_N'])for x,y,z in [(X,Y,a),(Z,T,b)]]
    doc=dict(model=v,t=t,policy=mode,observed=src,archive=sha(r),checker=sha(Path(__file__)),start=j,end=last,
        scored=False,changed_sources=changes,original=results[0],trial=results[1],
        alarms=sum(int(row['event'])>0 for row in rec['alerts']))
    write(O/v/f'低载-{mode}-{t}-{j}-{last}.json',doc)
    for x in results:
        print(t,j,last,x['steps'],round(x['body_mm'],4),round(x['net_degrees'],3),
           'peak',np.round(x['force']['peak_N'],2),'over',np.round(x['force']['above_reference_s'],2),'pairs',x['loaded_pairs'])
if __name__=='__main__':assert __debug__;check(*sys.argv[1:4],*map(int,sys.argv[4:]))
