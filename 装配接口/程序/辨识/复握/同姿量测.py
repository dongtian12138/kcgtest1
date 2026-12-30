"""Recompute the position- and force-controlled suffixes on both articles.
Do not append earlier phases or re-score any receipt."""
import json,sys,csv,math
from pathlib import Path
import numpy as np
from 槽边传力 import segment,table,sha,read,data
from 偏载实测 import trial
here=Path(__file__).resolve().parent
def same(p,q):
    h={}
    for k,w in [('2.f64',22),('thread.f64',18),('pressure.f64',12),('bearing.f64',9),('trace.csv.poses',31),('trace.csv.mesh',4),('trace.csv.guard',78),('trace.csv.sensing',14)]:
        a,b=data(p/k,w),data(q/k,w);n=min(len(a),len(b))
        z=np.flatnonzero(np.any(a[:n].view('<u8')!=b[:n].view('<u8'),axis=1))
        length=int(z[0] if len(z) else n)
        h[k]=dict(common=length,baseline=sha(p/k),change=sha(q/k),width=w)
    return h
def roll(p):
    a=table(p/'trace.csv.forces')
    m=np.memmap(p/'2.f64','<f8',mode='r').reshape(-1,22)
    x=m[:sum(int(r['steps'])for r in a if int(r['index'])<=int(a[0]['index'])+5),[19,13,7]]
    assert not np.any(m[:len(x),[21,15,9]])
    t=[int(np.sum(np.any(x>v,axis=1)))for v in (15,30)]
    y=np.cumsum(np.vstack((np.zeros((1,3)),x)),axis=0)
    return dict(steps=len(x),peak=x.max(0).tolist(),over15_s=t[0]/7680.,over30_s=t[1]/7680.,
        mean_ms={k:((y[w:]-y[:-w])/w).max(0).tolist()for k,w in [(1,8),(10,77),(100,768)]})
def C(e,v):
    a=e/'静置/C/C_L01';b=e/'恒握/C/C_L01';folder=v/'恒握';reg=read(folder/'登记.json')
    assert reg['source']==sha(here/'跨型号验握.py')
    assert sha(b.parent/'模型/control/load_guard.hpp')==reg['guard']==sha(e/'对槽同姿/carry/模型/control/load_guard.hpp')
    assert sha(a/'trace.csv.at_118')==sha(b/'trace.csv.at_118')
    common=same(a,b)
    x,y=[trial(p,118)for p in [a,b]]
    assert x['from_mm']==y['from_mm']
    r=dict(scored=False,code=sha(Path(__file__)),registration=sha(folder/'登记.json'),trial=sha(here/'偏载实测.py'),
           receipt=sha(b/'receipt.json'),common=common,before=x,after=y,loads=[roll(p)for p in [a,b]],unchanged_physics=True)
    r['paired_ran_as_planned']=bool(y['retained_mm']>x['retained_mm'] and not y['protections'] and
                                   not y['flange_steps'] and max(y['peak_by_finger_N'])<max(x['peak_by_finger_N']))
    (folder/'C_L01.json').write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
    for k in [x,y]:print(k['retained_mm'],k['peak_by_finger_N'],k['protections'],k['gate'])
def TE(e,v):
    root=e/'对槽同姿';folder=v/'对槽';prices={}
    for state in ['replay','carry','paced']:
        q=root/state/'TE_L09'
        if (q/'receipt.json').exists():prices[state]=[segment(q,223),roll(q)]
    doc=dict(scored=False,code=sha(Path(__file__)),analysis=sha(here/'槽边传力.py'),original=sha(folder/'恢复核对.json'),
          cases=prices,compare=same(root/'replay/TE_L09',root/'carry/TE_L09'))
    if 'paced'in prices:
        q=root/'paced/TE_L09';r=table(q/'trace.csv.paced')
        doc['pace_pair']=same(root/'carry/TE_L09',q)
        assert all(0<=float(k['effort_fraction'])<=1. for k in r)
        t=np.array([float(k['t'])for k in r]);a=np.array([float(k['angle'])for k in r])
        assert max(t)<=float(r[0]['limit'])+1e-7 and max(a)<=float(r[0]['reference'])-float(r[0]['remaining'])+1e-6
        assert np.all(np.diff(a)>=-1.e-8)
        doc['clock']=dict(source=sha(q/'trace.csv.paced'),registration=sha(folder/'时钟登记.json'),max_command_deg=float(a.max()),
              allowed_deg=float(r[0]['reference']),reserved_deg=float(r[0]['remaining']),elapsed=float(t.max()),time_limit=float(r[0]['limit']),
              max_command_rate_deg_s=max(float(v['rate'])for v in r),brake_start=float(r[-1]['brake']))
    (folder/'同姿方案.json').write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
    for k,(z,w)in prices.items():
        print(k,round(z['retained_since_turn_mm'],6),round(max(z['max_fingers_N']),3),w['over30_s'],z['alarm'])
if __name__=='__main__':
    assert __debug__;{'TE':TE,'C':C}[sys.argv[3]](Path(sys.argv[1]),Path(sys.argv[2]))
