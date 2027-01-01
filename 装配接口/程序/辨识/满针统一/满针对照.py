"""Public summary from the same-program registry and the original proofs.
Never grade partial runs. Include every locked S5-C launch from P54 and
retain even aborted jobs; identify P51/P52 launch history separately.
"""
from 公用 import *
import 可取证
from 同版统计 import stats
import io
view=W/'交付件/满针统一'
def collect():
    trial=[];profiles=[]
    for home in sorted((p for p in O.glob('P[0-9]*')if p.name[1:].isdigit()and int(p.name[1:])>=54),key=lambda p:int(p.name[1:])):
        v=home.name
        if not (home/'配对条件.json').is_file():continue
        version=read(home/'定版.json')
        if version['model']!='S5-C':continue
        from 压力版本 import check as check_numeric
        numerical=check_numeric(version)
        assert version['pairs']==128
        menu=read(home/'配对条件.json')
        assert menu['code']==version['root']and menu['drive']==version['assembly']['finish/continuous.cpp']
        assert len({s['instruction']for s in menu['matrix']})==1
        runview=view/v
        if not list((home/'记录').glob('C_L??/登记.json')):continue
        index=home/'同版整程.json'
        # The hold receipt and diagnostics arrive after initial
        # registration. Checking only the registration timestamp would
        # leave a previous 3-second result visible after a verified minute.
        ledgers=('登记.json','整程.json','环境核对.json','指力口径.json','撤手观测.json','求解中止.json','保持60秒.json')
        if not index.exists() or any(q.stat().st_mtime_ns>index.stat().st_mtime_ns
                  for f in (home/'记录').glob('C_L??') for q in (f/k for k in ledgers) if q.is_file()):
            import contextlib
            with contextlib.redirect_stdout(io.StringIO()):stats(v)
        raw=read(index)
        assert raw['version']==v and raw['identity']==version['root']
        assert raw['csv']==sha(home/'同版整程.csv')and raw['input_list']==sha(home/'配对条件.json')
        actual={k['t']:k for k in raw['cases']}
        waits={k['t']:k for k in raw['pending']}
        assert not set(actual)&set(waits)
        assert set(actual)|set(waits)=={q.parent.name for q in (home/'记录').glob('C_L??/登记.json')}
        package=None
        if (home/'离线复编.json').exists():
            build=read(home/'离线复编.json');target=runview/Path(build['archive']).name
            if target.is_file():
                assert sha(target)==build['sha']
                package=v+'/'+target.name
        profiles.append(dict(version=v,pressure=numerical,driver=menu['drive'],root=version['root'],mode=version['mode'],
                       digest=sha(index),external=menu['matrix'][0]['instruction'],package=package))
        for item in menu['matrix']:
            t=item['label'];i=int(t[-2:]);a=actual.get(t);w=waits.get(t)
            entry=dict(v=v,id=t,mode=item['lab'],supply=item['supply'],noise=item['noise'],quality=item['quality'],
                 environment='ground'if item['lab']=='地面'else'orbit',i=i,group=(i-1)//4,state='none')
            if a or w:
                r=home/'记录'/t
                reg=read(r/'登记.json');assert reg['from_tray'] and reg['program']==version['root']
                assert reg['controller']==menu['drive']and reg['case']==item['supply']
                assert (a or w)['input']==sha(r/'登记.json')
                entry.update(state='wait',registration=sha(r/'登记.json'))
            if a:
                assert a['program']==version['root']
                if a.get('partial'):
                    assert not a['complete'] and not a['short']
                    state='abort'
                else:
                    flags=可取证.check(v,t)
                    assert flags['approved']==a['complete'] and flags['short']==a['short']
                    assert a['evidence']==sha(r/'整程.json')
                    state='pass'if a['complete']else('hold'if a['short']and a['hold']is None else 'failed')
                    if state=='pass':
                        assert a['hold'] and a['stop_final']>0. and a['active_pairs']==128 and a['minimum_60_N']>0.
                        assert not a['unsupported_vote'] and not a['wire_contacts']
                assert state!='pass'or (not a.get('partial')and a['original']=='SEATED_AND_LOADED')
                entry.update(state=state,result=a['original'],stopped_at=a.get('aborted_stage'),peak=a['grip_max'],avg=a['mean100'],pins=a['active_pairs'],
                  normal=a.get('normal_sum_max'),point=a.get('single_point_max'),
                  attempts=a['turns'],body=a['body_final'],stop=a['stop_final'],hold=a.get('minimum_60_N'),alarms=a['alarms'],
                  clearance=a['fixture_steps'],wire=a['wire_contacts'],base=a['input'],proof=a['evidence'],
                  detail=(runview/'满针验证.html').exists() and (r/'整程.json').exists(),
                  replay=(runview/'实手回放.html').exists()and(runview/'回放数据'/(t+'.js')).exists()and
                        (home/'帧核对/显示回读'/(t+'.json')).is_file())
            trial.append(entry)
        checks={x['id']:x for x in trial if x['v']==v}
        for pair in raw['pairs']:
            assert all(checks[t]['state']=='pass' for t in pair['keys'])==pair['both_confirmed']
    early=read(O/'P51/入口故障.json')
    assert not early['counted']and not early['reached_finish']
    old=read(O/'P52/记录/C_L01/整程.json')
    assert old['original']=='STOP_GUARD'and not old['short_verified']
    data=dict(records=trial,profiles=profiles,method=sha(Path(__file__)),display=sha(HERE/'满针对照.in'))
    write(O/'跨环境索引.json',data)
    text=(HERE/'满针对照.in').read_text()
    assert text.count('@BUNDLE@')==1
    (view/'满针对照.html').write_text(text.replace('@BUNDLE@',json.dumps(data,ensure_ascii=False,allow_nan=False).replace('</','<\\/')))
    with (O/'跨环境整程.csv').open('w',encoding='utf-8-sig',newline='')as g:
        w=csv.writer(g,lineterminator='\n');w.writerow('版本 场景 工况 来料 条件 复核 原生 F1_N F2_N F3_N F1_100ms_N F2_100ms_N F3_100ms_N 末深_mm 末止口_N 保持最低止口_N 末承载对数 保护次数 程序SHA256 F1法向和_N F2法向和_N F3法向和_N F1单点法向_N F2单点法向_N F3单点法向_N'.split())
        for p in profiles:
            for a in trial:
                if a['v']!=p['version'] or a['state']=='none':continue
                w.writerow([a['v'],a['mode'],a['id'],a['supply'],a['quality'],a['state'],a.get('result'),
                 *a.get('peak',[None]*3),*a.get('avg',[None]*3),a.get('body'),a.get('stop'),a.get('hold'),a.get('pins'),a.get('alarms'),p['root'],*(a.get('normal')or [None]*3),*(a.get('point')or [None]*3)])
    shutil.copy2(O/'跨环境整程.csv',view/'跨环境整程.csv')
    print('independently registered',len(profiles),len([a for a in trial if a['state']!='none']))
if __name__=='__main__':assert __debug__;collect()
