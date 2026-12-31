"""Compare a locked primary trajectory with a post-hoc schedule ablation.
Only the initial motion through the decision point must be byte-identical.
Retain actual and estimated rotations; never assume full screw engagement.
"""
from pathlib import Path
import sys,csv,math
import numpy as np
from 比对实参 import read,sha,write,report
from 指令与驱动 import table,raw
from 同握验算 import digest,window
def folder(U,v,tag):
    q=U/v/'新策略/联试整程/整程'/tag;meter=q.with_name(tag+'-meter');trial=U/'独立诊断'/v/tag/'顺序/记录'
    out=report/v/'独立起步';reg=out/(tag+'_时序登记.json');d=read(reg)
    assert sha(Path(__file__).with_name('起扣时序对照.py'))==d['source']
    assert sha(q/'input.json')==d['input'] and sha(q/'finish/request.json')==d['request']
    assert sha(q/'finish'/('trajectory.csv.at_'+str(d['station'])))==d['state']
    return q,meter,trial,out,reg,d
def prefix(U,v,tag):
    q,meter,trial,out,reg,d=folder(U,v,tag)
    rows=table(q/'finish/trajectory.csv.forces');base=d['station']
    ts=table(trial/'trace.csv.order')
    t=next(b for b in ts if b['was_requested']=='1'and b['selected']=='0')
    assert t['drag']=='0'and t['recent_forward']=='1'
    choice=int(t['action']);assert base<choice<base+15
    before=round(float(rows[0]['t0'])*1920)
    start=sum(int(a['steps'])for a in rows if 0<=int(a['index'])<base)
    stop=sum(int(a['steps'])for a in rows if 0<=int(a['index'])<choice)
    same={}
    for name,k,w,div in [('thread.f64','finish/m2_steps.f64',18,1),('trace.csv.poses','finish/trajectory.csv.poses',31,1),
            ('trace.csv.sensing','finish/trajectory.csv.sensing',14,32),('trace.csv.guard','finish/trajectory.csv.guard',78,32),
            ('trace.csv.mesh','finish/trajectory.csv.mesh',4,1),('2.f64','2.f64',22,1),('pressure.f64','pressure.f64',12,1),('bearing.f64','bearing.f64',9,1)]:
        path=q/k if k.startswith('finish/')else meter/k
        offset=before if name=='bearing.f64'else 0
        old=raw(path,w)[offset+start//div:offset+stop//div];new=raw(trial/name,w)[:len(old)]
        if digest(old)!=digest(new):
            j=np.flatnonzero(np.any(old!=new,axis=1))
            raise AssertionError((name,j[:4]))
        same[name]=dict(rows=len(old),sha=digest(old))
    p=out/(tag+'_时序前缀.json')
    write(p,dict(verification=sha(Path(__file__)),registered=sha(reg),steps=stop-start,start=start,decision=t,record=same,
               physical_start=base,changed_request=choice,main_score_updated=False))
    print('shared',stop-start,'motion',base,'choice',choice,len(same),'streams')
def turns(f,a,low,high,root,primary):
    log=table(Path(str(f)+'.forces'));policy=table(Path(str(f)+'.policy'));facts=table(Path(str(f)+'.lock'))
    index=0;records=[]
    for s in log:
        j=int(s['index']);n=int(s['steps'])
        if j<0:continue
        if j>=low and j<=high and s['act']=='6':
            p=next(z for z in policy if int(z['index'])==j and z['record']=='turn')
            k=next(z for z in facts if int(z['index'])==j)
            w=a[index:index+n];digit=w[:,[19,13,7]];assert len(w)==n
            group=[v for v in log if j<=int(v['index'])<=j+5]
            free=[q for q in group if int(q['hand_contact_steps'])==0]
            records.append(dict(turn=j,actuator_deg=float(p['command_deg']),measured_palm_deg=float(p['wrist_deg']),estimated_deg=float(p['est_turn_deg']),
               ring_relative_deg=math.degrees(float(s['spin1'])-float(s['spin0'])),start_mm=float(s['depth0']),end_mm=float(s['depth1']),
               commanded_thrust_N=float(k['thrust_N']),body_gain_mm=float(s['depth1'])-float(s['depth0']),
               wrist_motion_mm=float(p['axial_mm']),estimated_moment_Nm=float(p['Mavg_Nm']),
               hand_peak_N=digit.max(0).tolist(),hand100_N=window(digit),turn_thread_peak_N=float(s['max_thread']),
               turn_guide_peak_N=float(s['max_guide']),no_ring_steps=int(s['no_ring']),
               unloaded_thread_low_N=min((float(y['min_thread'])for y in free),default=None)))
        index+=n
    return records
def compare(U,v,tag):
    q,meter,t,out,reg,d=folder(U,v,tag);p=out/(tag+'_时序前缀.json');first=read(p)
    assert first['verification']==sha(Path(__file__))and first['registered']==sha(reg)
    assert not read(t/'run.json')['warnings']
    anchor=d['station']
    x=turns(q/'finish/trajectory.csv',raw(meter/'2.f64',22),anchor,anchor+60,None,True)
    y=turns(t/'trace.csv',raw(t/'2.f64',22),anchor,anchor+30,None,False)
    assert x[0]==y[0]
    report0=dict(version=v,case=tag,source=sha(p),episode=sha(t/'run.json'),prefix=first['steps'],verification=sha(Path(__file__)),
        primary=x,diagnostic=y,protocol=table(t/'trace.csv.order'),events=table(t/'trace.csv.events'),
        post_hoc_only=True,primary_modified=False,counts_for_success=False,hardware_equivalence=False)
    write(out/(tag+'_时序结果.json'),report0)
    for title,rows in [('primary',x),('counterfactual',y)]:
        for z in rows:print(title,z['turn'],round(z['ring_relative_deg'],2),round(z['end_mm'],5),z['commanded_thrust_N'],round(z['turn_thread_peak_N'],2),round(max(z['hand_peak_N']),3))
if __name__=='__main__':assert __debug__;(compare if '--final'in sys.argv else prefix)(Path(sys.argv[1]).resolve(),*sys.argv[2:4])
