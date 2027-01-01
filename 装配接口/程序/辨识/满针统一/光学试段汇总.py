"""Independent summaries for the contact experiments. Each row is its
own physically continuous run from a recorded point. Never merge trials
or credit these rows to a controller that only shares a subroutine."""
from 进度 import *
from 控制身份 import identity
from 接触扇区 import get
from 分支复查 import audit as branch_check
from 受力全窗 import worst
from 落指观测复算 import evaluate
def summary(v,x,branches):
    name=x.relative_to(O/v).with_suffix('')
    q=read(x)
    point=D/v/name;d=point/'记录'
    first=read(point/'登记.json');receipt=read(d/'receipt.json')
    assert not receipt['scored']and not first['scored'] and receipt['registration']==sha(point/'登记.json')
    t=first['case'];mode=first['candidate']
    assert q['receipt']==sha(d/'receipt.json')and q['entry']==first
    release=[z for z in lines(d/'trace.csv.regrasp')if int(z['release'])]
    checked=lines(d/'trace.csv.qualification')
    departures=lines(d/'trace.csv.departure')
    votes=lines(d/'trace.csv.events');traces=lines(d/'trace.csv.forces')
    anchor=first['signals'][f"finish/trajectory.csv.at_{first['start']}"]
    h=get(v,d/'thread.f64',18);p=get(v,d/'2.f64',22)
    assert len(h)==len(p)==q['steps'] and not read(d/'run.json')['warnings']
    terminal=bool(release and departures and int(departures[-1]['packets'])==720 and
                  departures[-1]['observed']=='CLEAR' and traces[-1]['index']=='-1'and
                  int(traces[-1]['steps'])==23040)
    evidence_all=branch_check(v,d,p,q)
    branches.append(dict(path=name.as_posix(),version=v,case=t,step_count=len(h),mode=mode,
       raw_authorized=bool(release),origin=anchor,scored=False,receipt=sha(x),**evidence_all))
    if terminal:
        assert not p[-23040:,[4,10,16,9,15,21]].any()
        assert (h[-23040:,9:11]>0).all()and (h[-23040:,13]==128).all() and (h[-23040:,14]>0).all()
        assert float(departures[-1]['withdrawal_mm'])>=39.
        assert q['held3'] and len(release)==1
    assert q['held3']==terminal and np.allclose(p[:,[19,13,7]].max(0),q['peak'])
    measure=O/v/'测角核对'/('-'.join(name.parts)+'.json')
    if not measure.exists():evaluate(v,t,name.as_posix())
    seen=read(measure)
    assert seen['source']==sha(point/'登记.json') and seen['pilot']
    assert all(max(w['open_normal_N'])==0. for w in seen['beam'])
    action=[]
    for m in q['grips']:
        if m['mode']!=6:continue
        j=int(m['index'])
        act=next(z for z in traces if z['index']==str(j))
        evidence=next((y for y in checked if y['turn']==str(j)),None)
        key=next((y for y in seen['beam']if y.get('grasp')==j),None)
        a0=next((z for z in release if z['turn']==str(j)),None)
        r=dict(version=v,path=name.as_posix(),supply=t,start=first['start'],action=j,mode=mode,
            duration=len(h),origin=anchor,drive=first['program']['program'],sensor=seen['estimator'],optics=seen['camera'],
            controller_bundle=identity(v,first['program']),
            new_view=bool(key),angle=key['contact_phase']if key else None,phase_error=key['err']if key else None,
            advance_mm=m['advance_mm'],depth_mm=m['depth_mm'],motion_deg=m['relative_deg'],maximum_shoulder_N=m['max_stop'],
            maximum_100ms_torque_Nm=m['torque100_Nm'],geometry=m['normal'],friction=m['friction'],peak=m['hand_peak_N'],
            interval=m['hand_100ms_N'],grasp_alerts=[z for z in votes if int(z['index'])==j and int(z['event'])>0],
            raw_authorized=bool(a0),accepted=bool(a0 and not evidence_all['veto']),
            hold3=bool(a0 and evidence_all['unobstructed']),**evidence_all,window=evidence,scored=False,prototype=sha(x))
        if a0:
            assert evidence and evidence['challenge_n']=='600'and int(evidence['current'])==1 and int(evidence['above_work'])==1
            assert float(evidence['actual_work_J'])>float(evidence['required_J'])
            r.update(minimum_shoulder_N=h[-23040:,10].min(),minimum_thread_N=h[-23040:,9].min(),
                     minimum_pairs=int(h[-23040:,13].min()),retraction_mm=float(departures[-1]['withdrawal_mm']))
        action.append(r)
    return action
def run():
    out=[];branches=[]
    for v in ('P55','P56','P57','P58','P59','P60','P61'):
        for x in sorted((O/v/'同抓').glob('*/*/*.json')):
            q=read(x)
            if 'optics'not in q.get('entry',{}).get('program',{}):continue
            out+=summary(v,x,branches)
    print('independent grip records',len(out))
    records=O/'视觉落指'
    write(records/'同起点换抓.json',dict(reader=sha(Path(__file__)),unscored=True,grips=out,branches=branches,screen=sha(HERE/'分支复查.py')))
    with (records/'同起点换抓.csv').open('w',newline='',encoding='utf-8-sig') as out0:
        w=csv.writer(out0,lineterminator='\n')
        w.writerow('来料 动作 起点持有者 控制方式 真实起握角度_折合45度 实转度 本抓末深度_mm 本抓止口峰_N 本抓传矩100ms_Nm F1峰_N F2峰_N F3峰_N 保护 无干涉许可 本抓无干涉保持3秒 末段最低止口_N 控制摘要 物理起点 原始开手许可 本段末物理保持3秒 法兰步数 手线记录数 干涉原因 整段含法兰F1_N 整段含法兰F2_N 整段含法兰F3_N'.split())
        for x in out:
            def fmt(y):return ''if y is None else round(y,6)
            w.writerow([x['supply'],x['action'],x['version'],x['mode'],fmt(x['angle']),fmt(x['motion_deg']),fmt(x['depth_mm']),
                fmt(x['maximum_shoulder_N']),fmt(x['maximum_100ms_torque_Nm']),*[fmt(y)for y in x['peak']],len(x['grasp_alerts']),
                int(x['accepted']),int(x['hold3']),fmt(x.get('minimum_shoulder_N')),x['controller_bundle'],x['origin'],int(x['raw_authorized']),int(x['physical_hold3']),
                x['fixture_steps'],x['wire_rows'],x['veto'],*[fmt(z)for z in x['segment_plug_fixture_peak_N']]])
if __name__=='__main__':assert __debug__;run()
