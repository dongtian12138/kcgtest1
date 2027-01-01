"""Audit the held-out supply separately from every L condition. Reuse the
same native and independent verification. A second attempt on a previously
seen supply is reported as a retest, even when the first one failed."""
from 公用 import *
from 独立来料 import frozen, verify, templates
from 可取证 import check
def profiles(v):
    d=O/v;path=d/'独立供件预登记.json'
    if not path.is_file():return {}
    a=read(path);z=verify()
    assert a['supplemental']and a['algorithm']==read(d/'定版.json')['root']
    assert a['proposal']==sha(frozen)and a['stage']=='configuration_only'
    assert z['selected']not in z['inventory']['excluded']
    rows={x['name']:x for x in a['matrix']}
    assert len(rows)==len(a['matrix'])==4 and templates=={k:b['template']for k,b in rows.items()}
    for p in rows.values():
        assert p['scene']['id']==z['selected']!=p['old_id']
    return rows
def summarize(v):
    d=O/v;menu=read(d/'定版.json');plans=profiles(v)
    registrations=sorted((d/'记录').glob('C_H??/登记.json'))
    all_draws=[(y,read(y))for y in O.glob('P*/记录/C_H??/登记.json')]
    extra={};pending=[]
    if not registrations:return extra,pending
    assert plans
    for path in registrations:
        q=path.parent;t=q.name;meta=read(path);plan=plans[t]
        assert meta['experiment']==t and meta['lab'] in ('地面','轨道')
        assert meta['source_profile']==plan['template'] and meta['extra_draw']==sha(frozen)
        assert meta['started']>read(frozen)['planned_utc'] and meta['from_tray']
        assert meta['scene']==plan['scene'] and meta['recipe']==plan['settings']==sha(q/'设定.toml')
        assert meta['harness']==plan['trial_profile'] and meta['program']==menu['root']==plan['program']
        assert meta['controller']==menu['assembly']['finish/continuous.cpp']==plan['controller']
        assert meta['guard']==menu['assembly']['control/load_guard.hpp']
        assert meta['assessment']==menu['assembly']['finish/evaluate.py']
        if not (q/'整程.json').is_file():
            pending.append(dict(t=t,reason='求解中止'if (q/'求解中止.json').exists()else '未完成验证'))
            continue
        evidence=check(v,t);actual=read(q/'实际装载.json');data=read(q/'整程.json')
        assert evidence['condition']==plan['scene']and actual['quality']==meta['quality']
        assert actual['program']==plan['program']and actual['config']==evidence['sensor']
        observed=read(q/'环境核对.json')
        assert observed['v']==v and observed['trial']==t and observed['complete_record']
        assert observed['scene']==plan['scene']and observed['orbit']==(meta['lab']=='轨道')
        short=evidence['short'];held=None
        if (q/'保持60秒.json').exists():
            h=read(q/'保持60秒.json');held=h['observed']
            assert short
            if held:
                obs=h['summary']
                assert obs['total']==460800 and obs['bad_steps']==0 and obs['pair_min']==128
                assert min(obs['low_stop_N'],obs['low_thread_N'])>0 and obs['touching_steps']==0
        assert bool(held and short)==evidence['approved']
        previous=sorted({y.parent.parent.parent.name for y,x in all_draws if x['scene']['id']==meta['scene']['id'] and
             x['started']<meta['started']and y.parent.parent.parent.name!=v})
        extra[t]=dict(t=t,scene=meta['lab'],supply=meta['case'],quality=meta['quality'],evidence=sha(q/'整程.json'),
             extra_draw=sha(frozen),prior_versions=previous,proposal=sha(d/'独立供件预登记.json'),template=plan['template'],
             program=menu['root'],original=data['original'],short=short,hold=held,complete=evidence['approved'],
             grip_max=data['peak'],mean100=data['peak100'],alerts=data['alarms'],pairs=data['end_pairs'],
             hardware=sha(q/'环境核对.json'),control=actual['config'],table=actual['table'],manifest=evidence['receipt'])
    return extra,pending
def write_summary(v):
    a,p=summarize(v);root=O/v
    assert a or p
    write(root/'独立供件结果.json',dict(v=v,separate_from_L=True,observer=sha(Path(__file__)),verified=list(a.values()),other=p))
    lines=['# 预留来料的双环境试验','','[预先登记](独立供件预登记.json)的来料与原 L 的 32 个条件分开统计。同一来料的地面和轨道属于配对试验。若在其他版本中已经使用过，列出先前版本，结果仅作复验。','','|编号|环境|来料|条件|原生结果|3 秒|60 秒|指峰 N|保护次数|此前使用的版本|','|---|---|---|---|---|---|---|---:|---:|---|']
    for t,r in a.items():
        yes=lambda x:'通过'if x else '未通过'
        lines.append(f"| [{t}](记录/{t}/整程.json) | {r['scene']} | {r['supply']} | {r['quality']} | {r['original']} | {yes(r['short'])} | {yes(r['hold'])if r['hold']is not None else '未核验'} | {max(r['grip_max']):.2f} | {r['alerts']} | {', '.join(r['prior_versions'])or '无'} |")
    lines+=['']+[r['t']+' '+r['reason']for r in p]
    (root/'独立供件结果.md').write_text('\n'.join(lines).rstrip()+'\n')
if __name__=='__main__':assert __debug__;write_summary(sys.argv[1])
