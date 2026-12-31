"""Export one count per original task, policy and version. Completed
60-second checks are deliberately separate from individual gate votes."""
from pathlib import Path
import sys,csv,io,json
from 比对实参 import report,read,write,sha,canonical
here=Path(__file__).resolve().parent
def result(v,r):
    name=r['name'];x=report/v/'地面';f=name+'.json'
    def source(folder):return x/folder/f
    a=read(source('整程'));z=read(source('开手逐次'));end=read(source('末端'));g=read(source('保护回读'));cmd=read(source('指令与驱动'))
    assert z['source']==end['evidence']==sha(source('整程'))
    assert z['manifest']==end['trial']==a['receipt']['trial_manifest']==cmd['trial']
    assert g['evidence']==sha(source('指令与驱动'))and g['code']==sha(here/'保护回读.py')
    assert r['input']==a['receipt']['current_input']and end['controller']==r['controller']
    assert a['original_evaluator_unchanged']and not a['passed']and a['pin_pairs']==0
    mech=a['mechanical_observation'];proof=a['force_check']
    wide=None
    if mech:
        assert a['native_ok'] and a['grade']=='INCOMPLETE'and a['actual_retreat_mm']>0.
        assert set(k for k,p in a['checks'].items()if not p)=={'pins_and_threads_retained'}
        assert not z['approved_before_contact'] and z['release']is not None
        assert end['hold']['n']==end['hold']['clear_steps']==end['hold']['simultaneous']==23040
        assert not a['cable_ledger']['events']and a['cable_ledger']['geometric_overlaps']==0
        assert not read(source('腕座净空'))['unresolved']
        assert read(source('手臂安装'))['rigid_error_mm']<1.e-6
        assert read(source('显示回读'))['trial']==z['manifest']
        assert read(source('逐帧指面'))['steps']==a['steps']
        assert read(source('全程止推'))['records']==a['steps']
        assert cmd['wire']['remaining_deg']>=0
        h=read(source('离手保持'));wide=h['windows'][-1]
        assert h['evidence']==a['receipt']['trial_result']and h['rows']==460800
        assert all(b['matched'] and b['sha']==b['source']for b in h['streams'].values())
        if h['observed']:
            assert wide['supported']and wide['bad_steps']==0 and min(wide['low_stop_N'],wide['low_thread_N'])>0.
            assert not(h['hand_steps']or h['fixture_steps']or h['wire_touches'])
    held=bool(mech and h['observed'])
    label='撤手并保持60秒'if held else '保持中失载'if mech else '止口无载却撤手'if z['approved_before_contact']else '保护后未撤手'if g['onsets']and not a.get('actual_retreat_mm')else '未完成整程'
    raw=a['forces'];decision=a.get('witness_epochs')or{};p=decision.get('permitted')or{}
    byid={q['open']:q for q in z['openings']}
    old=[]
    for item in a.get('pair',[]):
        j=int(item['open']);record=byid[j]
        if all(item[k]=='1'for k in ('prior_work','work','ok'))and item['regular']=='0'and record['pictures']==1:
            old.append(dict(open=j,depth=record['body_mm'],remaining_um=record['nominal_remaining_um'],loaded=record['first_contact_before_or_during_open'],
               current_permission=record['permitted']))
    y=dict(版本=v,来料=name,样本=r['scene'],用途='新增来料' if r.get('extra')else '开发来料',机械结果=label,三秒通过=mech,六十秒通过=held,
       原判=a['grade'],原核验返回码=a['native_rc'],主试仿真秒=round(a['elapsed'],5),主试物理步数=a['steps'],旋转段数=a['turns'],
       实际净转角度=round(end['angle_deg'],6),终深毫米=round(end['end_mm'],7),首次止口承载动作=z['first_contact'],
       初次认可开手动作=p.get('first'),最终许可开手动作=z['release'],是否抵肩前放行=z['approved_before_contact'],撤手位移毫米=a.get('actual_retreat_mm'),
       止口最低三秒_N=proof['stop_min_N']if proof else None,止口最低六十秒_N=wide['low_stop_N']if wide else None,牙面最低六十秒_N=wide['low_thread_N']if wide else None,
       最高单指_N=max(raw['峰N']),最高单指百毫秒_N=max(raw['窗口峰100msN']),任一指超过30N累计秒=raw['任一超30秒'],任一指超过15N累计秒=raw['任一超15秒'],
       保护触发次数=g['onsets'],保护保持包数=g['active_packets'],复位次数=g['resets'],走线方法=r['plan']['method'],走线相对角度=r['plan']['relative'],
       线束实际扭转峰值度=cmd['wire']['final_peak_deg'],线束预算度=cmd['wire']['limit_deg'],
       运动参数_SHA256=r['controller'],动作表_SHA256=r['plan']['actions'],执行库_SHA256=r['plan']['compiled'],程序_SHA256=r['program'],整程清单_SHA256=z['manifest'])
    for i in range(3):
        for k,m in [('瞬时','峰N'),('一毫秒','窗口峰1msN'),('百毫秒','窗口峰100msN')]:y[f'F{i+1}{k}峰_N']=raw[m][i]
    return y,old
def all_cases(tags):
    data=[];events={};counters={}
    for v in tags:
        obs=read(report/v/'实参.json');s=read(report/v/'统一登记.json')
        assert obs['registration']==sha(report/v/'统一登记.json')
        cases=obs['data'];assert len(cases)==len(set(x['name']for x in cases))
        common=['A_L01','A_L05','A_L09'];assert [q['name']for q in cases[:3]]==common
        assert all(len({x[n]for x in cases})==(2 if v=='V7' else 1) for n in ('controller',))
        assert len({x['program']for x in cases})==1
        if v!='V7':assert len({x['plan']['actions']for x in cases})==1
        fixed=[];extra=[]
        for x in cases:
            a,off=result(v,x);data.append(a)
            events[v+'/'+x['name']]=off
            target=extra if x.get('extra')else fixed;target.append(a['六十秒通过'])
        counters[v]=dict(development=dict(held=sum(fixed),tested=len(fixed)),additional=dict(held=sum(extra),tested=len(extra)))
    output=io.StringIO();csvout=csv.DictWriter(output,data[0].keys(),lineterminator='\n');csvout.writeheader();csvout.writerows(data)
    f=report/'同版逐例.csv';f.write_text(output.getvalue(),encoding='utf-8-sig')
    write(report/'同版汇总.json',dict(code=sha(Path(__file__)),csv=sha(f),groups=counters,reverse_order_evidence=events,
          note='Retrospective checks on the same logged sensor stream, not simulated alternate histories. A case belongs to one input and one controller. No pooled generalization estimate.'))
    print(counters)
if __name__=='__main__':assert __debug__;all_cases(sys.argv[1:])
