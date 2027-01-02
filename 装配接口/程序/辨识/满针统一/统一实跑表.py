"""One frozen algorithm, separate paired nominal and supplemental rolls.
Use only the registrations in the original study plan. Never substitute
an earlier control or count a pilot for a missing result."""
from 进度 import *
from 可取证 import check
import contextlib,io

def cell(v,t,config):
    folder=O/v/'记录'/t
    item=dict(version=v,t=t,status='未启动',approved=False,sampled=False,concluded=False)
    anchor=folder/'登记.json'
    if not anchor.exists():
        if (O/v/'外部中断'/t/'现场.json').exists():item['status']='曾中断，待重跑'
        return item
    r=read(anchor)
    assert r['from_tray'] and r['program']==config['root'] and r['lock']==sha(O/v/'定版.json')
    assert r['controller']==config['assembly']['finish/continuous.cpp']and r['guard']==config['assembly']['control/load_guard.hpp']
    assert r['assessment']==config['assembly']['finish/evaluate.py']and r['recipe']==sha(folder/'设定.toml')
    item.update(scenario=r['case'],lab=r['lab'],enrolled=sha(anchor),status='待核验',program=r['program'],sensor=r['quality'])
    if (folder/'求解中止.json').exists():
        x=folder/'求解中止.json';z=read(x)
        assert not z['complete']and z['registered']==sha(anchor)
        item.update(status='求解中止',reason=z['assessment'],evidence=sha(x),concluded=True,
                  partial=True,peak_N=[r['levels'][0]for r in z['partial_peak']],mean100_N=[r['levels'][3]for r in z['partial_peak']])
        return item
    f=folder/'整程.json'
    if not f.is_file() or not (folder/'环境核对.json').is_file():return item
    with contextlib.redirect_stdout(io.StringIO()):proof=check(v,t)
    original=read(f);state=read(folder/'实际装载.json');env=read(folder/'环境核对.json')
    assert state['program']==proof['execution']==r['program']and state['fresh'] and env['complete_record']
    assert env['scene']==r['scene'] and proof['condition']==r['scene']
    assert bool(env['orbit'])==(r['lab']=='轨道')
    assert original['short_verified']==proof['short'] and original['pairs']==128
    short=original['short_verified'];ready=proof['approved']
    item.update(sampled=True,record=sha(f),status='三秒通过，保持待核验' if short else '整程未通过',
             grade=original['original'],short=short,concluded=not short,peak_N=original['peak'],
             mean100_N=original['peak100'],duration30_ms=original['over30_ms'],alerts=original['alarms'],
             evidence=sha(f),aligned=sha(folder/'实际装载.json'))
    if (folder/'保持60秒.json').is_file():
        block=read(folder/'保持60秒.json');a=block['summary'];assert short and a['total']==460800
        assert ready==bool(block['observed'])
        item.update(status='完整通过'if ready else '保持未通过',concluded=True,approved=ready,
                   hold=sha(folder/'保持60秒.json'),low_stop=a['low_stop_N'],low_thread=a['low_thread_N'],
                   pairs=a['pair_min'],support_bad=a['bad_steps'],recontact=a['touching_steps'])
        if ready:
            assert item['pairs']==128 and a['bad_steps']==a['touching_steps']==0
            assert min(a['low_stop_N'],a['low_thread_N'],a['seal_low_N'])>0
    if short:item.update(sim_s=original['sim_s'],turns=original['num_rotations'],gap=original['geometry']['min_gap_mm'])
    return item

def description(a):
    if a['status']=='未启动':return '未启动'
    if a['status']=='曾中断，待重跑':return '[曾中断，待重跑](外部中断/'+a['t']+'/现场.json)'
    href='保持60秒' if 'hold'in a else '整程' if a['sampled'] else '求解中止' if a['concluded']else '登记'
    return '['+a['status']+'](记录/'+a['t']+'/'+href+'.json)'
def show(a,key,mode=max):
    return ('%.2f'%mode(a[key])+('（中止前）'if a.get('partial')else ''))if key in a else '—'
def build(v):
    home=O/v;plan=read(home/'补充核验方案.json');config=spec(v)
    assert config['root']==plan['algorithm']
    matrix={x['label']:x for x in read(home/'配对条件.json')['matrix']}
    nominal=plan['primary']
    assert nominal==['C_L%02d'%n for n in range(1,20,2)]
    families=[(a,b,matrix[a]['supply'].split('_')[0])for a,b in zip(nominal[::2],nominal[1::2])]
    extras=[(q['conditions'][0]['tag'],q['conditions'][1]['tag'],str(q['conditions'][0]['id']))for q in plan['extras']]
    allnames=nominal+[t for u,vv,_ in extras for t in (u,vv)]
    z={t:cell(v,t,config) for t in allnames}
    for u,w,k in families+extras:
        for t,title in ((u,'地面'),(w,'轨道')):
            if 'lab'in z[t]:
                assert z[t]['lab']==title and z[t]['scenario'].split('_')[0]==k
                assert z[t]['sensor']==('原条件'if t in nominal or t.startswith('C_H')else'放宽')
        if 'enrolled'in z[u]and'enrolled'in z[w]:
            reg=[read(home/'记录'/n/'登记.json')for n in (u,w)]
            assert all(reg[0][key]==reg[1][key]for key in ('program','recipe','harness','guard','assessment','rig','contact','controller'))
    # The external seek envelope and the program are different quantities.
    # Compare command parameters and executed scene settings independently.
    configs=[(q,read(home/'记录'/q/'登记.json'))for q in nominal if 'enrolled'in z[q]]
    stamp={};envelopes={}
    for q,a in configs:
        assert a['task']==matrix[q]['preset']
        assert a['harness']==matrix[q]['harness'] and a['original']==matrix[q]['baseline']
        profile=tomllib.loads((home/'记录'/q/'设定.toml').read_text())
        assert profile['cell']==a['task']and canonical(profile)==matrix[q]['full']
        assert canonical({k:profile[k]for k in ('seek','turn')})==a['motion']
        # The preregistered instruction deliberately factors out the
        # wrist acquisition noise. The motion stamp above includes it.
        normalized={k:dict(x) for k,x in profile.items() if k!='cell'}
        assert normalized['seek'].pop('white_force')==matrix[q]['noise']
        assert canonical(normalized)==matrix[q]['instruction']
        core={k:a[k]for k in ('motion','program','rig','controller','guard','assessment','contact','harness','nominal')}
        core['control_without_cell']=canonical({k:x for k,x in profile.items() if k!='cell'})
        if not stamp:stamp=core
        assert stamp==core
        cell_cfg=a['task']
        window=tuple(cell_cfg[k]for k in ('half_arc_deg','cable_turn_deg','seconds'))
        other={k:x for k,x in cell_cfg.items()if k not in ('half_arc_deg','cable_turn_deg','seconds')}
        if envelopes:assert other==next(iter(envelopes.values()))['unchanged']
        row=envelopes.setdefault(window,dict(request=cell_cfg,unchanged=other,records=[],supplies=[]))
        row['records'].append(q);name=a['case'].split('_')[0]
        if name not in row['supplies']:row['supplies'].append(name)
    approved=sum(z[q]['approved'] for q in nominal)
    complete_pairs=sum(z[x]['approved']and z[y]['approved'] for x,y,_ in families)
    closed=sum(z[q]['concluded']for q in nominal);pending=sum('enrolled'in z[q]and not z[q]['concluded']for q in nominal)
    table=[f'# {v} 的同版装配核对','',
      f'五种供件各两种环境，共 10 项。完整通过 {approved} 项，已出结论 {closed} 项，运行或复核中 {pending} 项，未启动 {10-closed-pending} 项。地面和微重力都完整通过的供件有 {complete_pairs} 种。','',
      '每次均从托盘独立起步。完整通过要求实际接触旋进、抵肩承载、松手撤离、原生验收，并在共 60 秒的观察中保持 128 对接合、工作牙和止口承载、密封受压与手指脱离。控制、保护和验收程序以同一个冻结版本核对。','']
    reports=[f'[{label}]({fn}.md)'for label,fn in [('实装环境和净空','实装对照'),('载荷峰与传感延迟','载荷整程表')] if (home/(fn+'.md')).exists()]
    if reports:table+=[' · '.join(reports),'']
    for data,name in ((families,'五种原始供件'),(extras,'补充核验，单独统计')):
        table+=['## '+name,'','|供件|地面|微重力|地面合力峰 N|微重力合力峰 N|地面 100 ms 峰 N|微重力 100 ms 峰 N|',
                '|---|---|---|---:|---:|---:|---:|']
        for u,w,k in data:
            label=k if data==families else k+((' 复验供件' if plan.get('previous')else ' 预留供件') if u.startswith('C_H') else ' 联合扰动')
            table.append('| '+' | '.join([label,description(z[u]),description(z[w])]+[show(z[n],col)for col in ('peak_N','mean100_N')for n in (u,w)])+' |')
        table+=['']
    table+=['合力峰是整条轨迹中最高的单指合力模，百毫秒列取各指连续 100 ms 均值的最大值。各指法向力之和、单个接触点法向力和合力并不相同。1867 使用 L 任务登记的较宽寻键范围与线束角程，控制器不按照供件编号选动作。扰动会同时改变腕力白噪声和相机测量，不能单项归因。','']
    if configs:
        table+=['## 同版控制和外部任务设置','',
             '逐次核对了原条件登记。除 cell 中下列三项外，抓取、寻键与旋紧参数、控制程序、接触模型、线束、保护和评分文件一致。三项设置来自原 L 任务。申请半宽用于生成寻键扫描，整圈时允许在既有余量内扫过起点。寻键时限只约束寻键阶段。实际转角与整程耗时需另看轨迹。','',
             '|供件|申请寻键半宽 °|线束角程设置 °|寻键时限 s|',
             '|---|---:|---:|---:|']
        for limits,item in envelopes.items():
            table.append('| '+'、'.join(item['supplies'])+' | '+' | '.join(f'{n:g}'for n in limits)+' |')
        table+=['','[原任务与配置](配对条件.json) · [程序、参数和每次运行的摘要](统一实跑表.json)','']
    stopped={}
    for file in sorted((home/'外部中断').glob('*/现场.json')):
        before=file.parent;old=read(file);t=before.name
        assert t in z and t not in nominal and old['v']==v and old['t']==t and not old['completed']and not old['scored']
        assert old['registration']==sha(before/'登记.json')and old['loaded']['program']==config['root']
        meta=read(before/'登记.json')
        assert old['loaded']['fresh']and meta['recipe']==sha(before/'设定.toml')
        state='等待从托盘重跑'
        receipt=before/'重跑核对.json'
        paired=None
        if 'enrolled' in z[t]:
            fresh=read(home/'记录'/t/'登记.json')
            assert {k:q for k,q in fresh.items()if k!='started'}=={k:q for k,q in meta.items()if k!='started'}
            assert old['last_log_utc']<fresh['started']
            state='已重新起步'
        if receipt.exists():
            spans=read(receipt)
            assert not spans['scored'] and spans['ungraded_interruption']==sha(file)
            assert spans['fresh_registration']==z[t]['enrolled']and spans['source']==sha(before/'信号摘要.json')
            matched=sum(q['matched'] for q in spans['streams'].values())
            state='['+str(matched)+' / '+str(len(spans['streams']))+' 路逐字节一致](外部中断/'+t+'/重跑核对.json)'
            paired=sha(receipt)
        stopped[t]=dict(last=int(old['last_action']['index']),alerts=old['active_protection'],
            old=old['registration'],subject=sha(file),audit=paired,state=state)
    if stopped:
        table+=['## 中断记录','',
           '会话中断时，以下补充试验没有生成原生结果，未计入完整试验或成功次数。保留原登记、未完成动作之前的记录和保护事件。重新起步沿用原有模型、控制器、噪声与供件，从托盘开始，不读中断状态。核对列只比较原始信号已有的字节。','',
           '|工况|中断前最后一条完整动作记录|中断前保护次数|与重跑核对|','|---|---:|---:|---|']
        for t,d in stopped.items():
            table.append(f"|[{t}](外部中断/{t}/现场.json)|{d['last']}|{d['alerts']}|{d['state']}|")
        table+=['']
    baseline=spec('P69')
    assert baseline['baseline']==config['baseline']
    pairs=[]
    for t in nominal[::2]:
        if not z[t]['approved']:continue
        a=read(home/'记录'/t/'登记.json');b=read(O/'P69/记录'/t/'登记.json')
        assert all(a[k]==b[k]for k in ('case','lab','quality','scene','task','motion','original','harness','recipe','contact','assessment','rig'))
        old=cell('P69',t,baseline)
        assert old['approved']
        pairs.append(dict(t=t,supply=a['case'],peak_before=max(old['peak_N']),peak_now=max(z[t]['peak_N']),
            mean_before=max(old['mean100_N']),mean_now=max(z[t]['mean100_N']),earlier=old['evidence'],
            ms_before=sum(old['duration30_ms']),ms_now=sum(z[t]['duration30_ms'])))
    if pairs:
        table+=['## 与 P69 对照的地面条件','',
            '只比较同一原始输入、机械条件和验收方法下双方均完整通过的记录。时间为三指分别超过 30 N 的累计值，两指同时超出按两指计。','',
            '|供件|P69 合力峰 N|本版合力峰 N|P69 百毫秒峰 N|本版百毫秒峰 N|P69 累计 ms|本版累计 ms|',
            '|---|---:|---:|---:|---:|---:|---:|']
        for p in pairs:
            table.append('| '+p['supply'].split('_')[0]+' | '+' | '.join(f'{p[k]:.2f}'for k in ('peak_before','peak_now','mean_before','mean_now','ms_before','ms_now'))+' |')
    table+=['','试验限于带线 J599 S5-C 满针仿真，未验证无针样件的换向空程、实物扭矩或实机指尖载荷。手册的 15 N 指尖最大操作力与仿真多点接触合力口径不同，不应将 30 N 统计线解读为实机许可。有限个确定性输入不能直接推算现场成功概率。','',
            '冻结程序摘要 `'+config['root']+'`。']
    write(home/'统一实跑表.json',dict(v=v,code=config['root'],main=nominal,extras=extras,runs=z,primary_passed=approved,
      common_nominal=stamp,nominal_envelopes=list(envelopes.values()),interrupted_launches=stopped,
      primary_finished=closed,primary_pending=pending,matched_pairs=complete_pairs,baseline=pairs,reader=sha(Path(__file__))))
    (home/'统一实跑表.md').write_text('\n'.join(table)+'\n')
    print(v,approved,closed,pending,complete_pairs,len(pairs))
if __name__=='__main__':assert __debug__;build(*sys.argv[1:])
