"""Summarise only independently observed records. The V10 reference
always refers to this same input. No cross-version success aggregation."""
from 支点 import *
from 整程复核 import same,audit_case
import statistics,math,io

def record(d,t):
    k=t+'.json';z=read(d/'整程'/k)
    v=read(d/'末端'/k);assert v['evidence']==sha(d/'整程'/k)
    h=d/'离手保持'/k
    cut=read(h)['windows'][-1]if h.is_file()else None
    good=bool(z['mechanical_observation']and cut and read(h)['observed'])
    data=z['forces']
    heights=read(d/'跨抓进给'/k)['motion']
    grip=read(d/'开手逐次'/k)['openings']
    ledger={x['action']:x for x in read(d/'反向运动'/k)['segments']}
    timeline=[dict(index=x['index'],degree=ledger[x['index']]['ring_socket_deg'],wrist=ledger[x['index']]['hand_socket_deg'],
              ring=x['actual_ring_body_deg'],cmd=x['command_deg'],body_mm=x['end_mm'],feed=x['body_advance_mm'])
              for x in heights]
    return dict(ver=d.parent.name,signed=sha(d/'整程'/k),grade=z['grade'],original=z['native_ok'],held=good,
        seconds=z['elapsed'],steps=z['steps'],withdrawal=z.get('actual_retreat_mm'),
        peak_N=[data['峰N']]+[data[f'窗口峰{x}msN']for x in [1,10,100]],
        seconds_over=data['任一超30秒'],reverse=read(d/'反向运动'/k)['loaded_reverse_command'],
        open=grip,angle=timeline,missing=v['shown'],reactions=cut,alarm=read(d/'保护回读'/k)['onsets'],
        supported=z['mechanical_observation'],reason=z.get('reason'),end_mm=v['end_mm'],motion_slices=z['turns'],
        metrics=z['checks'],cable=z['cable_ledger']['events'],others=z['cable_ledger']['geometric_overlaps'],
        fixture_steps=sum(x['fixed_steps']for x in z['simultaneous']))

def compare(home,t,meta):
    d=home/'地面';f=t+'.json'
    get=lambda k:read(d/k/f)
    z=record(d,t)
    old=record(BASE/'地面',t)
    proof=get('放行边界')
    chosen=[x for x in proof['observed']if x['decision']]
    x=get('受力全窗')
    for idx,n in enumerate(['0','1','10','100']):
        z['peak_N'][idx]=[y['windows'][n]['N']for y in x['all']]
    assert z['peak_N'][0]==x['peak_N']
    wire=get('指令与驱动')['wire'];v=get('过程证据');grips=get('测功复算')['windows']['data']
    trigger=get('开手逐次');guards=get('保护回读')
    clearance=get('整程')['clearance']or{}
    trace={'long':[],'short':[]}
    for window,key in [('0','short'),('100','long')]:
        log=read(d/'步长细化'/t/(window+'.json'))
        trace[key]=[dict(factor=p['factor'],peak=max(p['window_N']['0']),mean=max(p['window_N'][window]),
                         points=p['contact_count'],level=p['hz'])for p in log['sequence']]
    device=get('观测重算')
    image=get('深度复查')
    if chosen:
        assert len(chosen)==1 and chosen[0]['opening']==trigger['release']
    test=chosen[0]if chosen else None
    z.update(fine=trace,first=v['first'],actual_open=v['permission'],issued=trigger['release'],
        torques=proof['observed'],pulses=grips,angles=device['angles'],flags=guards,
        released=test,observations=device['view_choice'],privacy=image['tests'],
        interval=v['intervals_s'],history=v['contact_history'],comparison=v['turns'],branches=v['first_distinct'],
        arms=get('手臂安装')['rigid_error_mm'],support=get('腕座净空')['relative_dofs'],
        flange_clear=clearance.get('min_gap_mm'),cable_clear=clearance.get('cable_reserve_mm'),
        proof_time=get('整程')['hold']and get('整程')['hold']['duration_s'],
        drive=wire,detail=x['all'],guide=get('受载寻键')['end_reported_mm'],
        torque=get('同窗传矩')['windows'],screened=get('双相机覆盖')['checks'],shadowed=get('支点比对')['trials'])
    if z['held']:
        z['samples']=[[float(u[k])for k in ('to_s','low_stop_N','low_thread_N','high_stop_N','high_thread_N')]
                      for u in table(d/'离手保持'/(t+'.csv'))]
        z['drift']=get('离手转角')['intervals'][-1]
        assert len(z['samples'])==240 and z['samples'][-1][0]==60
    return dict(tag=t,title=t.replace('_L',''),condition=meta['scene'],route=meta['route'],cell=meta['cell'],live=z,prior=old)

def aggregate(rows):
    n=len(rows);scores={}
    for key in ('prior','live'):
        items=[a[key]for a in rows];peaks=[max(q['peak_N'][0])for q in items];means=[max(q['peak_N'][3])for q in items]
        scores[key]=dict(held=sum(x['held']for x in items),any_peak_N=max(peaks),any_mean100_N=max(means),
            average_peak_N=sum(peaks)/n,mean_of_max_means100_N=sum(means)/n,median_peak_N=statistics.median(peaks),
            average_s=statistics.mean(x['seconds']for x in items),time_above30_s=sum(x['seconds_over']for x in items),
            per_finger_N=[max(row['peak_N'][0][i]for row in items)for i in range(3)],
            new_alarms=sum(row['alarm']for row in items))
    scores['change_percent']={k:100*(scores['live'][k]/scores['prior'][k]-1)
        for k in ('any_peak_N','average_peak_N','any_mean100_N','mean_of_max_means100_N','time_above30_s')
        if scores['prior'][k]}
    return scores

def collect(v,strict=True):
    spec,s=same(v,True);home=BASE.parent/v
    controls=[]
    for a in s['data']:
        if strict: audit_case(v,a)
        controls.append(compare(home,a['name'],a))
    return dict(version=v,lock=sha(home/'统一登记.json'),library=s['data'][0]['plan']['compiled'],settings=s['data'][0]['controller'],
       model=s['data'][0]['model'],patch=spec['changes'],cases=controls,overall=aggregate(controls))

def export(data):
    v=data['version'];d=BASE.parent/v
    meta=dict(version=v,source=sha(Path(__file__)),inputs=sha(d/'实参.json'),report=sha(HERE/'整程复核.py'),
        registry=data['lock'],library=data['library'],model=data['model'],summary=data['overall'],
        raw={x['tag']:x['live']['signed']for x in data['cases']},same_assembly_digest=True,
        description='Same five developer-known A conditions, same sequential design, independent fresh tray starts. Original electrical verdict and supplemental mechanical objective separate. No population success claim.')
    out=io.StringIO(newline='');c=csv.writer(out,lineterminator='\n')
    c.writerow(['工况','版本','原验收','含60秒机械完成','模拟秒','主旋段数','完整步数','保护触发次数',
        *[finger+span+'峰N'for span in ('瞬时','1ms','10ms','100ms')for finger in ('F1','F2','F3')],
        '任一指超30N合计秒','撤手毫米','60秒止口最小N','60秒牙面最小N','60秒最大轴漂移微米','整程摘要SHA256'])
    for x in data['cases']:
        for e in ['prior','live']:
            r=x[e];w=r['reactions']or{}
            c.writerow([x['tag'],r['ver'],r['grade'],int(r['held']),r['seconds'],r['motion_slices'],r['steps'],r['alarm'],
                *[val for a in r['peak_N']for val in a],r['seconds_over'],r['withdrawal'],w.get('low_stop_N'),
                w.get('low_thread_N'),w.get('max_abs_um'),r['signed']])
    (d/'五组逐例.csv').write_text(out.getvalue(),encoding='utf-8-sig')
    meta['table']=sha(d/'五组逐例.csv')
    write(d/'五组汇总.json',meta)
    print(json.dumps(data['overall'],ensure_ascii=False))
if __name__=='__main__':assert __debug__;export(collect(sys.argv[1]))
