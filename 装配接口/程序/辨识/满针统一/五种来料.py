"""Auditable five-supply comparison. No score is inferred from equality
with prior deployments. Include all selected starts, including failures."""
from 进度 import *
import contextlib,io
from 同版统计 import stats
from 控制身份 import registered
from 可取证 import check
from 压力版本 import check as solver
def collect(v,lab):
    assert lab in ('地面','轨道');d=O/v;m=spec(v)
    with contextlib.redirect_stdout(io.StringIO()):stats(v)
    profile=read(d/'配对条件.json');book=read(d/'同版整程.json')
    keys=[f'C_L{i:02d}'for i in range(1 if lab=='地面'else 3,21,4)]
    assert profile['code']==m['root']==book['identity']
    inputs={x['label']:x for x in profile['matrix']}
    sampled={k['t']:k for k in book['cases']}
    assert set(keys)<=set(sampled)
    observations=[];receipts=[];grades=[]
    for t in keys:
        z=sampled[t];p,g,q=paths(v,t)
        enroll=read(q/'登记.json');reg=inputs[t]
        assert z['input']==sha(q/'登记.json')
        assert z['scene']==lab==enroll['lab']==reg['lab']
        assert reg['quality']==z['quality']==enroll['quality']=='原条件'and reg['noise']==.1
        assert z['program']==enroll['program']==m['root']and enroll['lock']==sha(d/'定版.json')
        assert enroll['case']==z['supply']==reg['supply']
        assert enroll['from_tray'] and z['external']==reg['preset']
        assert enroll['controller']==m['assembly']['finish/continuous.cpp']
        assert enroll['guard']==m['assembly']['control/load_guard.hpp']
        assert enroll['assessment']==m['original']['finish/evaluate.py']
        assert not z.get('partial') and z['manifest']==sha(p/'manifest.json')
        cfg=read(q/'实际装载.json');export=read(q/'整程.json')
        assert cfg['fresh'] and cfg['result']==sha(p/'result.json')==export['record']
        assert cfg['table']==z['table']and cfg['config']==z['motion']
        assert cfg['compiled']==m['compiled']and not any(read(p/'input.json')[k]for k in ['reuse','branch','entry_only','pickup_only','from_grasp'])
        assert z['original']==read(p/'result.json')['outcome']
        entry=read(q/'环境核对.json')
        assert entry['complete_record']and entry['orbit']==(lab=='轨道')
        c=check(v,t)
        assert c['short']==z['short'] and c['approved']==z['complete']
        if z['short']:
            assert z['original']=='SEATED_AND_LOADED' and export['retained3']==23040
            assert not z['unsupported_vote']and z['wire_contacts']==z['fixture_steps']==0 and z['active_pairs']==128
            assert z['stop_final']>0 and min(export['hold']['stop_normal_sum_N'])>0
        sixty=q/'保持60秒.json';b=None
        if sixty.exists():
            b=read(sixty);assert b['observed']==z['complete']
            if z['complete']:
                h=b['summary']
                assert h['total']==460800 and h['bad_steps']==0 and h['touching_steps']==0
                assert h['low_stop_N']==z['minimum_60_N']and h['low_thread_N']>0 and h['pair_min']==128
        force=read(q/'操作力量级.json')
        assert force['physics']==sha(q/'整程.json')
        assert np.allclose(z['grip_max'],[max(i['resultants'][k]['peak_N']for i in force['stages'])for k in range(3)],atol=1.e-6,rtol=0)
        receipts.append(dict(table=cfg['table'],motion=cfg['config'],sensors=reg['instruction'],layout=enroll['harness'],
            controller=enroll['controller'],regulator=enroll['guard'],protection=enroll['assessment'],plant=enroll['contact']))
        observations.append(dict(label=t,lab=lab,case=z['supply'],record=sha(q/'整程.json'),exposed=sha(q/'操作力量级.json'),
           original=z['original'],loaded=z['active_pairs'],steps=export['steps'],short=z['short'],held=z['complete'],
           evidence60=sha(sixty)if sixty.exists()else None,min_stop_60_N=z['minimum_60_N'],
           min_teeth_60_N=b['summary']['low_thread_N']if b else None,fixture=z['fixture_steps'],cable=z['wire_contacts'],
           alarms=z['alarms'],turns=z['turns'],min_stop_3_N=export['hold']['stop_normal_sum_N'][0]if z['short']else None,
           forces=z['grip_max'],mean100=z['mean100'],normal=z['normal_sum_max'],time15=force['over_s'],
           width=enroll['task']['half_arc_deg'],cable_range=enroll['task']['cable_turn_deg']))
    assert len({canonical(i)for i in receipts})==1 and len({i['case'] for i in observations})==5
    s3=sum(r['short']for r in observations);s60=sum(r['held']for r in observations)
    verdict=dict(algorithm=v,program=m['root'],controller=registered(v),solver=solver(m),fixed_profile=receipts[0],
      set_title=lab,through_3s=s3,through_60s=s60,rows=observations,checker=sha(Path(__file__)))
    title=lab+'五种来料';write(d/(title+'.json'),verdict)
    triplet=lambda x:' / '.join(f'{a:.2f}'for a in x)
    fmt=lambda x:'—'if x is None else f'{x:.2f}'
    md=[f'# 满针 {v} · {lab}五种来料','',
      f'独立托盘起步 5 次。原生整程与离手 3 秒检查通过 **{s3}/5**，延长到 60 秒并通过 **{s60}/5**。每次单独计算，所有结果使用同一套执行文件、控制参数、动作表及判定程序。每次的起点、方向、噪声采样、实际接触及动作次数可以不同。','',
      '| 来料 | 原生及 3 秒 | 60 秒 | 接合对数 | 保护次数 | 止口最低反力 3 秒 / 60 秒 N |',
      '|---|---|---|---:|---:|---:|']
    for r in observations:
        t=r['label'];u='通过' if r['short']else r['original']
        h=('通过' if r['held']else '未通过')if r['evidence60']else ('核验中'if r['short']else '—')
        col=f'[{h}](记录/{t}/保持60秒.json)'if r['evidence60']else h
        md.append(f"| {r['case']} | [{u}](记录/{t}/整程.json) | {col} | {r['loaded']} | {r['alarms']} | {fmt(r['min_stop_3_N'])} / {fmt(r['min_stop_60_N'])} |")
    md+=['','## 三指接触力仿真记录','','下表按 F1、F2、F3 排列，每指分别取峰。最高 100 ms 一列为连续时间窗口内的平均合力峰值。各指合力是同一手指各个接触力矢量之和的模。','',
       '| 来料 | 瞬时峰 N | 最高 100 ms 均值 N | 超过 15 N 累计秒数 |',
       '|---|---|---|---|']
    for r in observations:
        md.append(f"| [{r['case']}](记录/{r['label']}/指力口径.json) | {triplet(r['forces'])} | {triplet(r['mean100'])} | {triplet(r['time15'])} |")
    md+=['','## 比较范围','',
      '本组使用原 L 的 0.10 N 腕力噪声条件。1867 使用 ±205° 线束预算与 180° 寻键半角，其余四组是 ±45° 和 39°。这是两类外部任务边界。控制器不按来料编号选择策略。样本参与过开发，不能据此推算对未知来料的成功率。','',
      '手册的 15 N 指尖操作力与多点接触合力口径不同。30 N 为研究比较值。仿真通过不代表符合实物操作力或已完成硬件测试。另见[手册与持续载荷](../手册与仿真载荷.md)。','',
      f'程序组合摘要为 `{m["root"]}`。控制与动作一致性核对见[逐项摘要]({title}.json)、[核对程序](../../../程序/辨识/满针统一/五种来料.py)及[双环境全部记录](双环境记录.md)。']
    (d/(title+'.md')).write_text('\n'.join(md)+'\n')
    print(v,lab,s3,s60,'max peak',max(max(u['forces'])for u in observations),'max 100 ms',max(max(u['mean100'])for u in observations))
if __name__=='__main__':assert __debug__;collect(*sys.argv[1:])
