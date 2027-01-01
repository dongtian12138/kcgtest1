"""Retrospective peak decomposition with *synchronous* force and moment
windows. No limit or verdict is changed and no history is sent to control."""
from 进度 import *
from 封存 import sample
import io
def trace(v,t):
    p,g,o=paths(v,t)
    z=read(o/'整程.json');e=read(o/'指力.json')
    assert z['record']==sha(p/'result.json') and z['force_record']==sha(o/'指力.json') and z['steps_7680']==e['late_steps']
    f=sample(v,t,'监测/2.f64',22);k=lines(p/'finish/trajectory.csv.forces')
    # Sentinel row -1 is a report about the existing final 3 s.
    # Its interval overlaps the final 3.2 s action.
    k=[r for r in k if int(r['index'])>=0]
    if not len(f) or not k:return
    assert (np.abs(f[:,1]-1/7680)<1e-11).all()and (np.diff(f[:,0])>0).all()
    assert len(f)==z['steps_7680']
    b=np.cumsum([int(r['steps'])for r in k]);assert b[-1]==len(f)
    # Keep native solver resolution. The F1..F3 columns are in reverse order.
    x=f[:,[19,13,7]];m=f[:,[20,14,8]]*.001
    above=np.maximum(0.,x-30.)/7680
    def moving(y,n):
        a=np.empty((len(y)+1,y.shape[1]));a[0]=0.
        np.cumsum(y,axis=0,out=a[1:]);return (a[n:]-a[:-n])/n
    def pack(start,n):
        end=start+n;avg=x[start:end].mean(0);tr=m[start:end].mean(0)
        j=np.searchsorted(b,start,side='right');l=np.searchsorted(b,end-1,side='right')
        return dict(start_zero=int(start),width=int(n),from_s=float(f[start,0]),to_s=float(f[end-1,0]),
             first=int(k[j]['index']),last=int(k[l]['index']),mode=int(k[j]['act']),mean_N=avg.tolist(),
             mean_Nm=tr.tolist(),total_Nm=float(tr.sum()),range_N=float(np.ptp(avg)))
    records=[]
    for interval in (1,768):
        F=moving(x,interval)if interval>1 else x
        winners=F.argmax(axis=0)
        for i,j in enumerate(winners):
            j=int(j);a=pack(j,interval)
            actual=e['all'][i]['windows']['100'if interval==768 else'0']
            assert actual['N']>=a['mean_N'][i]-1e-5
            a.update(finger=i+1,is_global=abs(a['mean_N'][i]-actual['N'])<1.e-5)
            records.append(a)
        del F
    a=moving(m,768).sum(axis=1)
    torque=pack(int(a.argmax()),768);del a
    high=[]
    for j,r in enumerate(k):
        lo=0 if not j else b[j-1];hi=b[j]
        if hi<=lo or x[lo:hi].max()<=30.:continue
        i,d=np.unravel_index(int(np.argmax(x[lo:hi])),(hi-lo,3))
        pulse=pack(int(lo+i),1)
        pulse.update(finger=int(d+1),above_Ns=above[lo:hi].sum(0).tolist(),over_ms=((x[lo:hi]>30).sum(0)*(1000/7680)).tolist())
        high.append(pulse)
    doc=dict(version=v,trial=t,source=sha(o/'整程.json'),signals=sha(o/'指力.json'),source_program=z['controller'],
        post_handoff=True,scored=False,reference_N=30,integrated_excess_Ns=above.sum(0).tolist(),highest=records,
        high_actions=high,torque_max_100=torque,reader=sha(Path(__file__)))
    write(o/'同步力矩与力峰.json',doc)
    h=max(records[:3],key=lambda r:max(r['mean_N']));c=max(records[3:],key=lambda r:max(r['mean_N']))
    print(v,t,h['first'],np.round(h['mean_N'],2),round(h['total_Nm'],3),'100ms',c['first'],np.round(c['mean_N'],2),round(c['total_Nm'],3),
       'excess',np.round(doc['integrated_excess_Ns'],2))
def table(v):
    fields='场景,来料,工况,原生结果,三秒通过,时窗,峰值指,起始动作,末动作,起始时间s,F1合力N,F2合力N,F3合力N,F1传矩Nm,F2传矩Nm,F3传矩Nm,总传矩Nm,窗内合力最大差N,交接后F1超30N积分Ns,交接后F2超30N积分Ns,交接后F3超30N积分Ns,证据'.split(',')
    out=io.StringIO();c=csv.writer(out,lineterminator='\n');c.writerow(fields)
    for path in sorted((O/v/'记录').glob('C_???/同步力矩与力峰.json')):
        o=path.parent;z=read(o/'整程.json');a=read(path);r=read(o/'登记.json')
        assert a['source']==sha(o/'整程.json')and a['source_program']==r['controller']
        for d in a['highest']+[a['torque_max_100']]:
            label='传矩100ms'if 'finger'not in d else '合力100ms'if d['width']==768 else '合力瞬时'
            row=[r['lab'],r['case'],o.name,z['original'],z['short_verified'],label,d.get('finger',''),d['first'],d['last'],d['from_s'],
                 *d['mean_N'],*d['mean_Nm'],d['total_Nm'],d['range_N'],*a['integrated_excess_Ns'],sha(path)]
            assert len(row)==len(fields)
            c.writerow([f'{x:.8f}' if type(x)is float else x for x in row])
    (O/v/'同窗载荷.csv').write_text(out.getvalue(),encoding='utf-8-sig')
if __name__=='__main__':
    assert __debug__
    for label in sys.argv[1:]:
        version,name=label.split('/')
        trace(version,name);table(version)
