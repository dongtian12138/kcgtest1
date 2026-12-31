"""Evidence-first, read-only dashboard for same-code and fixed-input tests.
Unfinished runs can be shown locally. Only closed receipts can be exported.
"""
from pathlib import Path
import json,hashlib,sys,csv,datetime,math,os
from 停止旁证 import usable_for_diagnosis
from 比对实参 import collect,report,root,read,sha,canonical
here=Path(__file__).resolve().parent
def table(f):
    with f.open()as s:return list(csv.DictReader(s))
def tail(f,fields):
    if not f.is_file()or not f.stat().st_size:return None
    with f.open('rb')as g:
        g.seek(max(0,f.stat().st_size-32768));s=g.read().decode('utf-8','replace').splitlines()
    return next((x.split(',')for x in reversed(s[:-1])if len(x.split(','))>=fields and x[0].isdigit()),None)
def result(data,i,folder,u,show):
    x=folder/i;out=x/'地面';tag=u['name'];t=tag+'.json';pub=out/'整程'/t
    r=dict(u,progress='等待运行记录',state='pending',elapsed=None,height=None,turns=[],current=None)
    if not pub.is_file():
        assert show is not None
        r['progress']='取件与搬运'
        f=show/i/'新策略/联试整程/整程'/tag
        cfg=tail(f/'finish/trajectory.csv',48)
        if cfg:
            rd=f/'finish/trajectory.csv.forces'
            if rd.exists():
                rows=[x for x in table(rd) if x['act']=='6'and x.get('max_stop') and x.get('spin1')]
                r.update(nturn=len(rows),turns=[dict(index=int(x['index']),end_mm=float(x['depth1']),degrees=math.degrees(float(x['spin1'])-float(x['spin0'])),stop_max_N=float(x['max_stop']))for x in rows])
            mode=int(cfg[2]);idx=int(cfg[1]);phase='换抓'
            if (f/'result.json').exists():phase='原生记录复核'
            elif idx>=int((u.get('plan')or{}).get('n',9999))-10:phase='撤手与复核'
            elif idx<=5:phase='柔顺交接'
            elif mode==6:phase='旋转'
            elif mode==5:phase='转移检查'
            elif mode==12:phase='接触测高'
            r.update(progress=phase,elapsed=float(cfg[0]),height=-float(cfg[6]),current=idx)
        else:
            snap=tail(f/'start/entry.csv',9)
            if snap:r.update(progress='接触寻键',height=-float(snap[4]),elapsed=float(snap[0]))
        return r
    q=read(pub);gate=q['checks'];proof=q.get('force_check')
    usable_for_diagnosis(out,q)
    assert q['receipt']['current_input']==u['input']
    assert q['model']==u['model'] and q['mission']==u['assembly']and q['controller']==u['guard'] and q['evaluator']==u['grade']
    assert q['original_evaluator_unchanged']and not q['part_of_registered_L_score']
    assert q['pin_pairs']==0 and not q['passed']
    final=q['mechanical_observation'];w=None;z=out/'离手保持'/t
    if z.is_file():
        doc=read(z);w=doc['windows'][-1]
        assert doc['evidence']==q['receipt']['trial_result']and doc['score_unchanged']==q['grade']
        assert all(x['matched'] for x in doc['streams'].values())
        assert doc['rows']==460800
        if doc['observed']:assert w['supported'] and not w['bad_steps']
        series=z.with_suffix('.csv');assert sha(series)==doc['samples']
        samples=table(series)
        assert len(samples)==240 and sum(int(p['total'])for p in samples)==460800
        assert all(int(p['total'])==1920 and float(p['to_s'])==.25*(k+1)for k,p in enumerate(samples))
        assert sum(int(p['bad_steps'])for p in samples)==w['bad_steps']
        assert min(float(b['low_stop_N'])for b in samples)==w['low_stop_N']
        assert min(float(b['low_thread_N'])for b in samples)==w['low_thread_N']
        r['series']=[[round(float(b[k]),5)for k in ['low_stop_N','low_thread_N']]+[int(b['bad_steps'])]for b in samples]
        r['total_bad']=w['bad_steps']

    passed=bool(final and w and doc['observed'])
    verdict='保持 60 秒'if passed else '延长保持中'if final and not w else '未持续承载'if final else '未达标'
    if not final and q['grade'].startswith('STOP_'):verdict='停止'
    if not final and gate.get('opened_and_withdrawn') and not gate.get('seat_reaction_seen'):
        verdict='撤手前未抵肩'
    power=out/'指令与驱动'/t
    if power.exists():
        stat=read(power);assert stat['trial']==q['receipt']['trial_manifest']
        r.update(wire=stat['wire'],sat=stat['total_s_by_digit'])
    turns=[b for b in q.get('ring_ledger',[])if b['kind']==6]
    terminal=out/'末端'/t
    r.update(state='held' if passed else 'review' if final and not w else 'stop',
          progress=verdict,verified_native=q['native_ok'],grade_L=q['grade'],why=q.get('reason'),nturn=q['turns'],source=sha(pub),
          elapsed=q['elapsed'],steps=q['steps'],mechanical=final,confirmed=passed,
          actual_withdrawal=q.get('actual_retreat_mm'),original_checks=gate,alarm=len([x for x in q.get('events',[]) if int(x['event'])>0]),
          cable_events=q['cable_ledger']['events'],minimum_stop=proof['stop_min_N']if proof else None,minimum_thread=proof['thread_min_N']if proof else None,
          hold=w['low_stop_N'] if w else None,hold_thread=w['low_thread_N']if w else None,hold_digest=sha(z)if w else None,
          F=q['forces']['峰N'],F100=q['forces']['窗口峰100msN'],F1=q['forces']['窗口峰1msN'],over30=q['forces']['任一超30秒'],
          over15=q['forces']['任一超15秒'],no_contact=sum(t['with_0_to_3_fingers'][0] for t in turns),
          proof_window=q.get('witness_epochs'))
    refined=out/'峰窗回读'/t
    if refined.is_file():
        record=read(refined);assert record['source']==sha(pub)
        top,=[v for v in record['windows'].values()if v['type']=='peak']
        r.update(factors=record['factors'],numerical=top['instants'])
    control=out/'开手逐次'/t
    if control.is_file():
        view=read(control);assert view['source']==sha(pub)
        r.update(decisions=view['openings'],early_permit=view['approved_before_contact'],first_stop=view['first_contact'])
    guards=out/'保护回读'/t
    if guards.is_file():
        protection=read(guards);assert protection['evidence']==sha(power)
        r.update(active_packets=protection['active_packets'],onsets=protection['onsets'])
    if terminal.exists():
        opt=read(terminal);assert opt['trial']==q['receipt']['trial_manifest']
        r.update(height=opt['end_mm'],turns=opt['motion'],route_key=opt['key'],angle=opt['angle_deg'])
    if i=='V10' and terminal.exists():
        motion=out/'跨抓进给'/t
        if motion.exists():
            check=read(motion);assert check['receipt']==sha(pub)
            turns=check['motion']
            assert [z['index']for z in turns]==[z['index']for z in r['turns']]
            assert all(abs(a['actual_ring_body_deg']-b['degrees'])<1e-7 for a,b in zip(turns,r['turns']))
            r.update(segments=turns,lag=check['possible_missed_feed_at'])
        energy=out/'复探做功'/t
        if energy.exists():
            proof=read(energy);assert proof['source']==sha(pub)
            r.update(probes=proof['probes'],sensitive=proof['work_flips'])
        images=out/'双相机覆盖'/t
        if images.exists():
            scans=read(images);assert scans['trial']==sha(pub)
            r['frames']=[dict(open=z['open'],sectors=[z['views'][k]['sectors']for k in ('fixed','wrist')])
                         for z in scans['checks']]
        abrupt=out/'中止段峰窗'/t
        if abrupt.exists():
            h=read(abrupt);assert h['source']==sha(pub)and not h['scored']
            r.update(factors=h['levels'],numerical=[max(a['peak_N'])for a in h['results']])
        timing=x/'独立起步'/(tag+'_分离方向.json')
        if timing.exists():
            s=read(timing);assert not s['scored'] and s['tag']==tag
            r['releaseTiming']=[dict(offset=z['pre_steps'],factor=z['factor'],after=z['zero_after_actual_touch_ms'],
                 depth=z['last_depth_mm'])for z in s['records']]
        hidden=x/'独立起步'/(tag+'_回中对照.json')
        if hidden.exists():
            s=read(hidden);assert not s['scored'] and s['t']==tag
            h=read(x/'独立起步'/(tag+'_回中手线.json'));assert h['evidence']==sha(hidden)
            diag=read(out/'固定视线'/t)
            r.update(cover=diag['samples'][-1]['first_visible'],restore=[
                dict(name=n,ok=y['compatible'],reacquire=y['gap']['reacquire']=='1',permit=y['gap']['permit']=='1',
                     wrist_deg=y['wrist_deg'],hand_clear=h['records'][n]['lower_mm'],stop=y['min_stop_N'])
                for n,y in s['records'].items()])
    return r
def payload(U,live):
    overall=dict(live=live,asof=datetime.datetime.now().astimezone().isoformat(timespec='seconds')if live else None)
    sets=[]
    versions=[v for v in ['V10','V9','V8','V7']if (report/v/'实参.json').exists()]
    for version in versions:
        directory=report/version
        # Finished input receipts survive lossless archival of the raw streams.
        logged=directory/'实参.json'
        if version not in ('V7','V8') and U and live:
            from 顺序实参 import collect as current
            current(U,version)
        elif U and (not logged.exists() or not read(logged)['complete_motion_logs'] or not read(logged)['all_started']):
            collect(U,version)
        record=read(directory/'实参.json');frozen=read(directory/'统一登记.json')
        assert record['registration']==sha(directory/'统一登记.json')
        assert record['all_started']and len([u for u in record['data']if not u.get('extra')])==3
        items=[result(record,version,report,u,U if live else None)for u in record['data']]
        if not live:assert all(x['state']in ('held','stop')for x in items)
        sets.append(dict(name=version,profiles=record['profiles'],plans=record['plans'],equal=record['same_control'],
                complete=record['complete_motion_logs'],baseline=record['compared_to'],cases=items,
                lock=record['registration'],native=frozen[version.lower() if version in ('V7','V8')else 'candidate']['source'],delta=record['observed_delta']))
    extra=[]
    for bundle in sets:
        if any(x.get('extra') for x in bundle['cases']):
            extra.append(dict(bundle,extra=True,cases=[x for x in bundle['cases']if x.get('extra')]))
            bundle['cases']=[x for x in bundle['cases']if not x.get('extra')]
    overall['sets']=[group for row in sets for group in [row]+[a for a in extra if a['name']==row['name']]]
    return overall
def render(out,data,local):
    d=dict(data,local=local)
    if local:
        for row in d['sets']:
            for u in row['cases']:
                u['canview']=(out.parent/row['name']/'回放数据'/(u['name']+'.js')).is_file()
    s=(here/'同版页面.in').read_text().replace('@@TRIALS@@',json.dumps(d,separators=(',',':'),allow_nan=False,ensure_ascii=False).replace('</','<\\/'))
    out.parent.mkdir(exist_ok=True,parents=True);temp=out.with_suffix('.tmp')
    temp.write_text(s);temp.replace(out)
    print(out.name,sha(out)[:16])
if __name__=='__main__':
    assert __debug__;u=Path(sys.argv[1]);live=sys.argv[2]=='live'
    data=payload(u,live)
    if not live:render(root/'同版装配核验.html',data,False)
    render(root.parent/'交付件/同版地面/统一验证.html',data,True)
