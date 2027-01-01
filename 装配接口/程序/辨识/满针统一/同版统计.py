"""One binary per report. Report all recorded starts, including incomplete
verification, without upgrading an intermediate physical state to a pass."""
import csv,json,sys,math
from pathlib import Path
from 可取证 import read,sha,check,O
def stats(v):
    home=O/v
    config=read(home/'定版.json');plan=read(home/'配对条件.json')
    cells={x['label']:x for x in plan['matrix']}
    assert plan['code']==config['root']
    data=[];pending=[];matrix=[];arm=config['assembly']
    for enroll in sorted((home/'记录').glob('C_L??/登记.json')):
        p=enroll.parent;t=p.name;sub=cells[t];r=read(enroll)
        assert r['program']==config['root']and r['controller']==arm['finish/continuous.cpp']and r['guard']==arm['control/load_guard.hpp']
        assert r['lock']==sha(home/'定版.json')and r['from_tray']and r['case']==sub['supply']
        assert r['original']==sub['baseline']and r['harness']==sub['harness']and r['lab']==sub['lab']
        if (p/'求解中止.json').exists():
            log=read(p/'求解中止.json');assert not log['complete']and not (p/'整程.json').exists()
            assert log['registered']==sha(enroll)and log['program']==config['root']and log['from_tray']
            last=log['partial_end'];digits=log['partial_peak']
            data.append(dict(t=t,scene=r['lab'],quality=r['quality'],supply=r['case'],program=config['root'],
                motion=log['config'],table=log['table'],external=sub['preset'],input=sha(enroll),recipe=r['recipe'],
                manifest=None,original=log['assessment'],short=False,hold=None,complete=False,unsupported_vote=None,
                body_final=last['depth_mm'],stop_final=last['stop_N'],active_pairs=last['loaded_pairs'],alarms=len(log['alerts']),
                grip_max=[j['levels'][0]for j in digits],mean100=[j['levels'][3]for j in digits],
                above30_ms=[j['above30_ms']for j in digits],turns=None,handoff_mm=None,partial=True,aborted_stage=log.get('stage','turn'),
                cable_peak_N=log['environment']['peak_wire_load_N'],wire_contacts=log['wire_count'],fixture_steps=log['fixture'],
                evidence=sha(p/'求解中止.json'),env=sha(p/'求解中止.json'),reason=log['message']))
            continue
        if not (p/'整程.json').exists():
            pending.append(dict(t=t,lab=r['lab'],case=r['case'],input=sha(enroll)))
            continue
        z=check(v,t);a=read(p/'整程.json');obs=read(p/'实际装载.json')
        if not (p/'环境核对.json').exists():
            pending.append(dict(t=t,lab=r['lab'],case=r['case'],input=sha(enroll),native=a['original']))
            continue
        e=read(p/'环境核对.json')
        assert e['complete_record']and e['source']==sha(enroll)and e['program']==obs['program']
        assert e['scene']==r['scene']and e['orbit']==(r['lab']=='轨道')
        assert e['cable_length_mm'][0]>549.99 and e['cable_length_mm'][1]<550.01
        assert a['pairs']==128
        cont=None
        if (p/'保持60秒.json').exists():
            pack=read(p/'保持60秒.json')
            cont=pack['observed']
            assert cont==z['approved']and pack['metal_pairs']==128 and pack['history_128']
        measured={}
        if (p/'指力口径.json').exists():
            contact=read(p/'指力口径.json')
            assert contact['evidence']==sha(p/'整程.json') and contact['order']==['F1','F2','F3']
            measured=contact['maximum_N']
            if not a['fixture_count']:
                assert max(abs(u-w)for u,w in zip(measured['resultant'],a['peak']))<1.e-4
        withdrawal={}
        if (p/'撤手观测.json').is_file():
            withdrawal=read(p/'撤手观测.json')
            assert withdrawal['official']==sha(p/'整程.json') and withdrawal['manifest']==obs['manifest']
            assert withdrawal['handoff_mm']==a['handoff']
        q=read(p/'控制标尺.json')
        approvals=[x for x in q['check']if x['raw_approval']]
        bad=any(not x['supported']for x in approvals)
        if z['approved']:assert not bad and not a['wire_entries'] and a['end_pairs']==128 and a['end_seat_N']>0.
        data.append(dict(t=t,scene=r['lab'],quality=r['quality'],supply=r['case'],program=config['root'],motion=obs['config'],
            table=obs['table'],external=sub['preset'],input=sha(enroll),recipe=r['recipe'],manifest=obs['manifest'],
            original=a['original'],short=z['short'],hold=cont,complete=z['approved'],unsupported_vote=bad,
            body_final=a['end_depth_mm'],stop_final=a['end_seat_N'],active_pairs=a['end_pairs'],alarms=a['alarms'],
            grip_max=a['peak'],mean100=a['peak100'],above30_ms=a['over30_ms'],turns=a['num_rotations'],handoff_mm=a.get('handoff'),
            withdrawal_mm=withdrawal.get('command_mm'),observed_clear_mm=withdrawal.get('minimum_mm'),
            normal_sum_max=measured.get('normal'),single_point_max=measured.get('point'),
            cable_peak_N=e['peak_wire_load_N'],wire_contacts=a['wire_entries'],fixture_steps=a['fixture_count'],
            minimum_60_N=pack['summary']['low_stop_N']if cont else None,eligibility=approvals,
            evidence=sha(p/'整程.json'),env=sha(p/'环境核对.json')))
    by={r['t']:r for r in data}
    for i in range(1,33,4):
        for a in (i,i+1):
            l='C_L%02d'%a;r='C_L%02d'%(a+2)
            if not any(k in by for k in (l,r)):continue
            x=[by[k]for k in (l,r)if k in by]
            for key in ('program','motion','table','external','recipe','quality','supply'):
                assert all(z[key]==x[0][key]for z in x)
            matrix.append(dict(keys=[l,r],supply=x[0]['supply'],quality=x[0]['quality'],
                                both_present=len(x)==2,both_confirmed=len(x)==2 and all(z['complete']for z in x)))
    groups={}
    for scene in ['地面','轨道']:
        subset=[j for j in data if j['scene']==scene]
        groups[scene]=dict(checked=len(subset),native=sum(x['short']for x in subset),held60=sum(x['complete']for x in subset),
                          solver_abort=sum(x['original']=='solver_abort'for x in subset),unsupported=sum(x['unsupported_vote']is True for x in subset))
    output=home/'同版整程.csv'
    with output.open('w',encoding='utf-8-sig',newline='')as fp:
        w=csv.writer(fp,lineterminator='\n')
        w.writerow('工况 环境 来料 条件 原生结果 独立复核3秒 延长60秒 末深度_mm 末止口_N 承载对数 F1瞬时_N F2瞬时_N F3瞬时_N F1百毫秒_N F2百毫秒_N F3百毫秒_N 保护次数 无承载许可 线束力峰_N 程序 交接深度_mm 撤手指令_mm 撤手窗最小实测位移_mm F1法向和_N F2法向和_N F3法向和_N F1单点法向_N F2单点法向_N F3单点法向_N'.split())
        for x in data:
            fmt=lambda z:''if z is None else '通过'if z else '未通过'
            w.writerow([x['t'],x['scene'],x['supply'],x['quality'],x['original'],fmt(x['short']),fmt(x['hold']),
                        round(x['body_final'],7),None if x['stop_final']is None else round(x['stop_final'],5),x['active_pairs'],*[round(j,4)for j in x['grip_max']+x['mean100']],
                        x['alarms'],''if x['unsupported_vote']is None else int(x['unsupported_vote']),round(x['cable_peak_N'],4),x['program'],
                        x.get('handoff_mm'),x.get('withdrawal_mm'),x.get('observed_clear_mm'),*(x.get('normal_sum_max')or [None]*3),*(x.get('single_point_max')or [None]*3)])
    doc=dict(version=v,identity=config['root'],cases=data,pairs=matrix,by_scene=groups,pending=pending,
             input_list=sha(home/'配对条件.json'),source=sha(Path(__file__)),csv=sha(output))
    (home/'同版整程.json').write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
    print(v,groups,'incomplete',len(pending))
if __name__=='__main__':assert __debug__;stats(sys.argv[1])
