"""Independent measurements from every integration step, in physical F1/F2/F3 order."""
from 起点 import *
import numpy as np,csv
def vectors(path,n,kind='d'):
    if not path.stat().st_size:return np.empty((0,n),dtype=kind)
    a=np.memmap(path,dtype=kind,mode='r').reshape(-1,n)
    assert np.isfinite(a).all(),path
    return a
def interval(a,hz,ms):
    """Exact peak average of a step-held force. Both boundary alignments matter."""
    n,r=divmod(hz*ms,1000)
    if n+(r>0)>len(a):return np.array([np.nan]*3)
    cum=np.vstack((np.zeros(3),np.cumsum(a,axis=0,dtype='d')))
    diff=cum[n:]-cum[:-n]
    if not r:return diff.max(0)/n
    return np.maximum((diff[:-1]+r/1000*a[n:]).max(0),
                      (diff[1:]+r/1000*a[:-n]).max(0))/(n+r/1000)
def peak_run(mask):
    d=np.diff(np.r_[False,mask,False].astype('int8'))
    a,b=np.flatnonzero(d==1),np.flatnonzero(d==-1)
    return int((b-a).max(initial=0))
def measure(a,hz):
    assert len(a)>0 and np.isfinite(a).all()
    k,i=np.unravel_index(a.argmax(),a.shape)
    hi=(a>30).any(axis=1)
    z={'峰N':float(a[k,i]),'主指':f'F{i+1}','峰序号':int(k),'前步N':float(a[k-1,i]) if k else None,
       '超30秒':float(hi.sum()/hz),'超15秒':float((a>15).any(axis=1).sum()/hz),
       '超30最长ms':peak_run(hi)/hz*1000,'超30积分Ns':float(np.maximum(a-30,0).sum()/hz),
       '重触':int(((a[:-1]==0)&(a[1:]>0)).sum()),'重触即超30':int(((a[:-1]==0)&(a[1:]>30)).sum())}
    for label,x in [('峰',a.max(0)),('1ms',interval(a,hz,1)),('10ms',interval(a,hz,10)),('100ms',interval(a,hz,100)),('超30s',(a>30).sum(0)/hz)]:
        for j,f in enumerate(x):z[f'F{j+1}_{label}']=float(f) if np.isfinite(f) else None
        if label.endswith('ms'):z[label]=float(max(x)) if np.isfinite(x).all() else None
    return z
def final_check(steps,hz,eligible):
    x=steps[-3*hz:]
    if len(x)!=3*hz or not eligible:return {'保持':False,'末止口N':None,'末牙面N':None,'末密封N':None,'最少针位':None,'有手步数':None}
    tooth,rim,pins,seal=x[:,[9,10,13,14]].min(0)
    hand=np.any(x[:,11:13]!=0.,axis=1)
    return {'保持':bool(not hand.any() and tooth>0 and rim>0 and pins==128 and seal>0),'末止口N':float(rim),
        '末牙面N':float(tooth),'末密封N':float(seal),'最少针位':int(pins),'有手步数':int(hand.sum())}
def records(p):
    if not p.exists():return []
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def table(p,recs):
    p.parent.mkdir(exist_ok=True,parents=True)
    fields=list(dict.fromkeys(k for d in recs for k in d))
    t=p.with_name(p.name+'.tmp')
    with t.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader()
        for d in recs:w.writerow({k:('%.10g'%v if isinstance(v,float) else v) for k,v in d.items()})
    os.replace(t,p)
def assess(d):
    st=read(d/'status.json');pilot=read(d/'pilot.json')
    nm,ix,*rest=d.name.split('_')
    a=pilot['参数']
    at=a['at'];idx=int(ix)
    assert a['tag']==d.name
    src=T/'接续'/a['resume']/f'trajectory.csv.at_{at}'
    q=read(d/'时钟.json') if nm.startswith('加密') else None
    if q:assert q['parent']==sha(src)
    else:assert sha(src)==sha(d/src.name)
    hz=q['hz'] if q else 7680
    output=vectors(d/'digits.f32',24,'f4')
    z=vectors(d/'steps.f64',18)
    g=vectors(d/'trajectory.csv.guard',78)
    assert len(output)==len(z)
    F=np.linalg.norm(output[:,15:].astype('d').reshape(-1,3,3)[:,::-1],axis=-1)
    first=hashlib.sha256(g[0,:43].tobytes()).hexdigest()
    if idx<4 and not rest:
        base=L/'审查/开发记录'/('弹性原控'+['','放宽','另件','轨道'][idx])
        stamp=read(base/'接触转换.json')
        assert sha(src)==stamp['起点状态']
        if hz==7680:assert first==stamp['首拍输入'] and F[0].tolist()==stamp['首步合力'],d
    votes=records(d/'trajectory.csv.qualification')
    permit=bool(votes and votes[-1]['current']=='1')
    rows=[r for r in records(d/'trajectory.csv.forces') if int(r['index'])>=0]
    n=0;details=[]
    for r in rows:
        i=int(r['index']);k=int(r['act']);m=n+int(r['steps'])
        if m==n:continue
        block=F[n:m]
        assert len(block)==m-n
        details.append(dict(组=d.name,动作=i,代号=k,时长=(m-n)/hz,末深mm=float(r['depth1']),
             实转度=float(np.degrees(float(r['spin1'])-float(r['spin0']))),止口峰N=float(r['max_stop']),
             牙面峰N=float(r['max_thread']),**measure(block,hz)))
        n=m
    if st['rc']==0:assert n==len(z)
    released=bool(st['rc']==0 and rows and int(rows[-1]['act'])==0 and int(rows[-1]['steps'])>=hz*3)
    end=final_check(z,hz,released)
    result=dict(组=d.name,方法=nm,起点=idx,开发件=a['case'],放宽=a['loose'],轨道=a['orbit'],首动作=at,
        积分Hz=hz,放行=permit,撤手=bool(released),**end,末段符合=bool(permit and end['保持']),误放=bool(permit and not end['保持']),
        转动段=sum(int(v['代号']==6) for v in details),末深mm=float(z[-1,16]),仿真秒=len(z)/hz,止口峰N=float(z[:,10].max()),
        牙面峰N=float(z[:,9].max()),**measure(F,hz),中止=st['reason'],起点摘要=sha(src),首拍摘要=first,
        载荷摘要=sha(d/'digits.f32'),机械摘要=sha(d/'steps.f64'),控制摘要=sha(d/'trajectory.csv.guard'),控制源=pilot['文件']['continuous.cpp'],
        握力源=pilot['文件']['load_guard.hpp'])
    return result,details
def main():
    rows=[];parts=[]
    for d in sorted((T/'预验').iterdir()):
        if not (d/'status.json').exists():continue
        if d.name.startswith('加密') and not (d/'时钟.json').exists():continue
        file=W/'结果/开发核对'/(d.name+'.json')
        if not file.exists() or '--refresh' in sys.argv:
            r,details=assess(d)
            save(file,dict(summary=r,actions=details))
        a=read(file)
        rows.append(a['summary']);parts.extend(a['actions'])
    rows.sort(key=lambda r:(r['起点'],r['首动作'],r['方法']!='L',r['方法']))
    for r in rows:
        if '--quiet' not in sys.argv:
            print(r['组'],r['末段符合'],r['转动段'],' '.join('%.2f'%(r[k] or 0) for k in ('F1_峰','F2_峰','F3_峰','100ms','超30秒','末止口N','末牙面N','止口峰N')),r['中止'])
    table(W/'结果/末段.csv',rows);table(W/'结果/末段分动作.csv',parts)
if __name__=='__main__':main()
