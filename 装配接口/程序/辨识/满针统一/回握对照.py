"""Independent comparisons. Each row starts on its own original attempt.
A continuation must reproduce all six full overlap streams against the
same physical/control snapshot; no controller or solve is resumed here."""
from 进度 import *
from 起点与独立整程 import diff
from 接触扇区 import get
from 试段 import points,control
from 控制身份 import identity
from 临界复算 import sources
from 持握 import change_pinch
import io
def run(v,t,mode,j,k):
    path,d,r=points(v,t,j,k,mode);p,g,o=paths(v,t)
    a=read(r);p0=read(path/'登记.json')
    b=read(d/'receipt.json');assert b['registration']==a['inputs']==sha(path/'登记.json')
    assert p0==a['plan']and all(q is False for q in (p0['scored'],p0['from_tray'],a['score'],b['scored']))
    assert p0['program']==b['program']and not read(d/'run.json')['warnings']
    assert hashlib.sha256(control(v,mode).encode()).hexdigest()==p0['program']['program']
    header=(cmodel(v)/'control/load_guard.hpp').read_text()
    assert hashlib.sha256(change_pinch(mode,header).encode()).hexdigest()==p0['program'].get('regulator',hashlib.sha256(header.encode()).hexdigest())
    assert all(sha(p/q)==h for q,h in p0['inputs'].items())
    rows=lines(d/'trace.csv.forces');n=int(rows[0]['steps'])
    assert int(rows[0]['index'])==j and int(rows[0]['act'])==6
    b0=get(v,d/'2.f64',22);f0=get(v,d/'thread.f64',18)
    assert len(f0)==len(b0)==a['count']
    ext=None;ft=a['turns'];votes=a['release'];guards=a['alerts'];station=canonical(p0['inputs'])
    # The number of prospective grasps is a diagnostic bound. Do
    # not assume a fixed horizon or choose a branch by its outcome.
    extensions=list((O/v/'接续试段'/mode).glob(f'{t}_{j+1}_*.json'))
    assert len(extensions)<=1,extensions
    if extensions:
        extra,=extensions
        y=read(extra);root=(D/extra.relative_to(O)).with_suffix('');b=read(root/'登记.json');e=root/'记录'
        assert y['scored']==b['scored']==False and sha(root/'登记.json')==y['registration']
        assert b['source']==sha(r) and b['assembly']==p0['program'] and b['activation']==j+1
        assert b['limit']>k and extra.stem==f"{t}_{j+1}_{b['limit']}" and b['trial']==t
        assert not read(e/'run.json')['warnings'] and b['prefix']==n and not a['release']
        for suffix in ('','.ctrl'):
            key=f'finish/trajectory.csv.at_{j+1}'+suffix
            assert sha(d/(f'trace.csv.rest_{j+1}'+suffix))==b['inputs'][key]
        eq={}
        for item,width,step in sources:
            X=get(v,d/item,width);Y=get(v,e/item,width)
            h=0 if step==1 else int(np.searchsorted(X[:,0],Y[0,0]))
            ix=n if step==1 else h
            assert hashlib.sha256(X).hexdigest()==a['streams'][item]['sha']
            assert hashlib.sha256(Y).hexdigest()==y['streams'][item]['sha']
            assert len(X)-ix==y['streams'][item]['prefix'] and len(Y)>=len(X)-ix>0
            assert diff(X[ix:],Y)==len(X)-ix
            eq[item]=len(X)-ix
        b0=np.concatenate([b0[:n],get(v,e/'2.f64',22)])
        f0=np.concatenate([f0[:n],get(v,e/'thread.f64',18)])
        rows=rows[:1]+lines(e/'trace.csv.forces')
        assert len(f0)==len(b0)==sum(int(u['steps'])for u in rows if int(u['index'])>=0)
        assert np.max(abs(np.diff(b0[:,0])-1./7680))<1.e-8
        votes=y['votes'];guards=y['alerts'];ft=ft[:1]+y['turns']
        ext=dict(path=str(extra.relative_to(O)),digest=sha(extra),verified=eq)
    F=b0[:,[19,13,7]]
    c=np.cumsum(np.vstack((np.zeros((1,3)),F)),axis=0)
    approved=[int(q['turn'])for q in votes if int(q['release'])]
    alarms=[int(q['index'])for q in guards if int(q['event'])>0]
    held=bool(approved and int(rows[-1]['index'])==-1 and int(rows[-1]['steps'])==23040
      and np.all(f0[-23040:,[9,10,14]]>0.)and np.all(f0[-23040:,13]==128)
      and not b0[-23040:,[16,10,4,21,15,9]].any())
    assert held==bool(y['retained']if ext else a['clear3'])
    baseline=read(o/'接触分解.json')['records'];reference=next(q for q in baseline if q['index']==j)
    rg=[dict(index=h['index'],relative_deg=h['relative_deg'],advance_mm=h['advance_mm'],end_mm=h['depth_mm'],
        torque_100=h['torque100_Nm'],peak=h['hand_peak_N'],mean100=h['hand_100ms_N'])for h in ft if h['mode']==6]
    return dict(v=v,t=t,start=j,mode=mode,station=station,root=sha(r),control=identity(v,p0['program']),
        continuation=ext,steps=len(f0),candidate=rg,original=reference,contact=F.max(0).tolist(),
        sustained=((c[768:]-c[:-768])/768.).max(0).tolist(),alarms=alarms,approvals=approved,held3=held,
        collision_rows=int((b0[:,[21,15,9]]>0.).any(1).sum()),final_depth_mm=float(f0[-1,16]),final_stop_N=float(f0[-1,10]),
        min_stop3_N=float(f0[-23040:,10].min())if held else None,pairs_min=int(f0[:,13].min()))
def study():
    t='C_L19';checks=[]
    for v,j,items in [('P67',373,[('support_effort',378)]),('P69',193,[
                ('loaded_return',213),('support_pair',198),('support_effort',198)])]:
        group=[run(v,t,m,j,k)for m,k in items]
        assert len({e['station']for e in group})==1
        checks+=group
    for r in checks:
        print(r['v'],r['mode'],r['steps'],r['alarms'],r['held3'],np.round(r['contact'],2),round(r['final_depth_mm'],6))
    data=dict(reader=sha(Path(__file__)),scored=False,ungraded=True,records=checks)
    write(O/'P69/转移时机与握压.json',data)
if __name__=='__main__':
    assert __debug__;study()
