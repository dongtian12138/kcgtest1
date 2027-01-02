"""Build an offline copy for the local owner, including every completed
L rollout of this version. Do not stage the generated hardware, program
or the original manufacturer's assets for Git publication."""
from 公用 import *
import zipfile,io,datetime as dt
from 可取证 import check
from 控制身份 import registered
def archive(v):
    out=W/'交付件/满针统一';folder=out/v;info=O/v
    ix=read(info/'整程索引.json');doc=read(info/'同版整程.json')
    menu=read(info/'定版.json');program=read(info/'离线复编.json')
    assert not doc['pending']and ix['code']==doc['identity']==menu['root']
    from 独立供件验证 import summarize
    extra,pending=summarize(v)
    assert not pending and len(doc['cases'])+len(extra)==ix['total'] and ix['total']>=1
    if extra:
        assert set(extra)<=set(program['outside_L'])
        sidecar=read(info/'独立供件结果.json')
        assert sidecar['verified']==list(extra.values()) and not sidecar['other']
    page=folder/'满针验证.html';screen=folder/'实手回放.html';media=folder/'回放数据'
    assert ix['page']==sha(page) and program['sha']==sha(folder/program['archive']) and program['cold_build']
    cases=json.loads((media/'目录.js').read_text().strip().removeprefix('window.K_RUNS=').rstrip(';'))
    records={i['t']:i for i in doc['cases']}
    assert not set(records)&set(extra)
    records.update(extra)
    stopped={key for key,z in records.items() if z.get('partial')}
    assert set(ix['checks'])==set(records)
    assert set(records)-stopped=={k['id']for k in cases}
    for key in stopped:
        f=info/'记录'/key/'求解中止.json';q=read(f)
        assert q['assessment']=='solver_abort'and not q['complete']and q['native_score']is None
        assert not records[key]['short'] and not records[key]['complete']
        assert records[key]['evidence']==ix['checks'][key]==sha(f)
        assert not (media/(key+'.js')).exists()
    for row in cases:
        tag=row['id'];val=records[tag];q=info/'记录'/tag
        assert val['program']==menu['root'] and val['supply']==row['key']
        assert row['result']==val['original']and (media/(tag+'.js')).is_file()
        assert (info/'帧核对/显示回读'/(tag+'.json')).is_file()
        assert val['evidence']==ix['checks'][tag]==sha(q/'整程.json')
        assert check(v,tag)['approved']==val['complete']
        assert not val['short']or val['hold']is not None
    assert ix['complete']==sum(r['complete']for r in records.values())
    docs=['同版整程.json','同版整程.csv','定版.json','配对条件.json','整程索引.json','离线复编.json']
    docs += [p.name for p in info.glob('*五种来料.json')]
    have_plan=(info/'补充核验方案.json').is_file()
    if have_plan:
        from 统一实跑表 import build
        build(v)
        matrix=read(info/'统一实跑表.json')
        assert matrix['code']==menu['root'] and not matrix['primary_pending']
        for k,r in matrix['runs'].items():
            if k in records:assert r['approved']==records[k]['complete']
        docs+=['统一实跑表.md','统一实跑表.json','补充核验方案.json']
        for tag,data in matrix.get('interrupted_launches',{}).items():
            earlier=info/'外部中断'/tag
            assert data['subject']==sha(earlier/'现场.json')
            docs.extend(f'外部中断/{tag}/'+f.name for f in sorted(earlier.iterdir())if f.suffix in {'.json','.toml'})

        if (info/'载荷整程表.json').exists():
            digest=read(info/'载荷整程表.json')
            assert digest['program']==menu['root'] and digest['clock']==sha(info/'采样误差汇总.json')
            assert [x['t']for x in digest['trials']]==[t for t in matrix['main']if matrix['runs'][t]['sampled']]
            for q in digest['trials']:
                assert q['support_evidence']==sha(info/'记录'/q['t']/'旋进承载复核.json')
            docs+=['载荷整程表.md','载荷整程表.json','采样误差汇总.json']
        if (info/'实装对照.json').exists():
            hardware=read(info/'实装对照.json')
            assert hardware['primary']==matrix['main'] and hardware['patch']==sha(info/'数值求解差异.patch')
            for row in hardware['rows']:
                work=info/'记录'/row['t']
                assert row['model']==menu['root'] and row['environment_sha']==sha(work/'环境核对.json')
                assert row['force_sha']==sha(work/'操作力量级.json')and row['mechanical_sha']==sha(work/'五版实装核对.json')
                for a in row['refinement']:
                    assert a['data']==sha(work/f"换抓法兰-{a['first']}-{a['last']}.json")
            docs+=['实装对照.md','实装对照.json','数值求解差异.patch']
            for sub in ('腕部安装.json','腕部贴合.json'):
                docs.append('帧核对/'+sub)
            for tag in matrix['main']:
                for cat in ('手臂安装','腕座视场','腕座净空','显示回读','整程'):
                    docs.append(f'帧核对/{cat}/{tag}.json')



    if extra:docs+=['独立供件结果.json','独立供件预登记.json','独立供件结果.md']
    items={'满针验证.html':page,'实手回放.html':screen,program['archive']:folder/program['archive']}
    items.update({'回放数据/'+p.name:p for p in media.iterdir()if p.is_file()and p.suffix in ('.js','.txt')})
    items.update({'试验记录/'+r:info/r for r in docs})
    for tag in records:
        for p in (info/'记录'/tag).iterdir():
            if p.suffix in ('.json','.csv','.toml'):items[f'试验记录/记录/{tag}/'+p.name]=p
    assert all(p.is_file() and p.resolve()==p and p.is_relative_to(W)for p in items.values())
    name=v+'-实手回放与试验记录.zip';dest=out/name;temp=out/(name+'.partial')
    assert not temp.exists()and shutil.disk_usage(out).free>305*2**30
    notes=['# J599 第五版满针机械装配 · '+v,'','完整解压到同一文件夹，再用本机浏览器打开「满针验证.html」。有完整轨迹的试验可跳到手臂、腕座、抓持面、线缆和末态回放。若求解中止，仅列已测范围和原因，不补画后续动作。回放数据按时间抽取，只用于查看动作。原生结果和接触峰值按积分步独立复核。','',
        '「试验记录」中提供同版条件、整程、判定与持续保持记录。完整模型和仿真入口在本包内的「'+program['archive']+'」，它有单独的运行说明。未打包体积较大的高频原始日志和动作断点，它们在原研究工作区单独保留。','',
        '以下每项均为独立仿真。两类任务角程分开设置。没有进行实机操作。手册指尖操作力 15 N 与多点接触合力并非同一测量口径。','',
        '| 环境 | 来料 | 腕力噪声 N | 原生判定 | 3 秒 | 60 秒 | 三指最高合力 N |','|---|---|---:|---|---|---|---:|']
    for k in records.values():
        if extra and k['t']==next(iter(extra)):
            notes+=['','### 单独预登记的来料','','以下未混入原 L 条件统计。使用历史见「试验记录/独立供件结果.md」。','',
            '| 环境 | 来料 | 腕力噪声 N | 原生判定 | 3 秒 | 60 秒 | 三指最高合力 N |','|---|---|---:|---|---|---|---:|']
        if k['t']in stopped:
            notes.append(f"| {k['scene']} | {k['supply']} | {0.1 if k['quality']=='原条件'else 0.2:.2f} | 求解中止 | 未执行 | 未执行 | {max(k['grip_max']):.2f}（中止前） |")
            continue
        held=('通过'if k['complete']else '未通过')if k['hold']is not None else '未执行'
        notes.append(f"| {k['scene']} | {k['supply']} | {0.1 if k['quality']=='原条件'else 0.2:.2f} | {k['original']} | {'通过'if k['short']else '未通过'} | {held} | {max(k['grip_max']):.2f} |")
    notes+=['','控制摘要 `'+registered(v)+'`','', '程序清单 `'+menu['root']+'`']
    if '实装对照.md'in docs:
        notes[2:2]=['[手臂连接、线束、净空与压力求解设置](试验记录/实装对照.md)','']
    if '载荷整程表.md'in docs:
        notes[2:2]=['[指力峰、承载连续性和传感时差](试验记录/载荷整程表.md)','']
    if have_plan:
        notes[2:2]=['[五种来料双环境核对、与 P69 地面对照及独立供件验证](试验记录/统一实跑表.md)','']
    for tag in sorted(records):
        if (info/'记录'/tag/'间隙证据复读.json').is_file():
            folder2=info/'记录'/tag
            z=read(folder2/'间隙证据复读.json')
            assert z['official_sha']==sha(folder2/'整程.json')==ix['checks'][tag]
            assert z['geometry']==sha(folder2/'全姿态净空补查.json')
            assert not records[tag]['complete']and z['grade_unchanged']and not z['extended']
            notes+=['',f"补充核对发现 [{tag}](试验记录/记录/{tag}/间隙证据复读.json) 的原生间隙下界为 {z['native_lower_mm']:.6f} mm。复查全部 {z['audited_poses']:,} 个存档姿态后，间隙下界为 {z['rechecked_lower_mm']:.6f} mm。保留原验收未通过，不计入 60 秒保持。"]
    readme=('\n'.join(notes)+'\n').encode()
    index={k:sha(f)for k,f in items.items()};index['打开说明.md']=hashlib.sha256(readme).hexdigest()
    bag=''.join(f'{h}  {n}\n'for n,h in sorted(index.items())).encode()
    with zipfile.ZipFile(temp,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        z.writestr('打开说明.md',readme)
        for k,f in sorted(items.items()):z.write(f,k,compress_type=zipfile.ZIP_STORED if k.endswith('.zip')else zipfile.ZIP_DEFLATED)
        z.writestr('文件校验.sha256',bag)
    with zipfile.ZipFile(temp)as z:
        assert set(z.namelist())==set(index)|{'文件校验.sha256'} and z.read('文件校验.sha256')==bag
        for k,r in index.items():
            with z.open(k)as f:assert hashlib.file_digest(f,'sha256').hexdigest()==r
    temp.replace(dest)
    digest=sha(dest)
    dest.with_suffix('.sha256').write_text(digest+'  '+name+'\n')
    write(info/'离线验证集.json',dict(archive=name,sha256=digest,bytes=dest.stat().st_size,source=sha(Path(__file__)),
         registered=ix['total'],scored=ix['total']-len(stopped),stopped=sorted(stopped),outside_L=sorted(extra),hold60=ix['complete'],program=program['sha'],profile=sha(info/'同版整程.json'),
         page=sha(page),all_files=hashlib.sha256(bag).hexdigest()))
    print(v,digest,dest.stat().st_size,len(index),sorted(records))
if __name__=='__main__':assert __debug__;archive(sys.argv[1])
