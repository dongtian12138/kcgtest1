"""Report registered experiments by algorithm and environment.
Absence of a grade is neither a success nor an artificial failure.
"""
from 同版统计 import *
from 控制身份 import registered
from contextlib import redirect_stdout
import io,re

def page(v):
    with redirect_stdout(io.StringIO()):stats(v)
    d=O/v;r=read(d/'同版整程.json');pairs=r['pairs']
    cases={a['t']:a for a in r['cases']};pending={p['t']:p for p in r['pending']}
    plans={p['label']:p for p in read(d/'配对条件.json')['matrix']}
    assert len(cases)+len(pending)==len(set(cases)|set(pending))
    keys=sorted(set(cases)|set(pending));table=[]
    for t in keys:
        k=plans[t]
        if t not in cases:
            fields=['待复核','—','—','—','—','—','—','—']
        else:
            e=cases[t];sub=d/'记录'/t
            assert e['program']==r['identity']
            if e.get('partial'):
                label='试插求解中止' if e.get('aborted_stage')=='entry'else '求解中止';lo3=None
            else:
                z=read(sub/'整程.json')
                label='通过' if e['short'] else '未通过'
                lo3=z['hold']['stop_normal_sum_N'][0] if e['short'] else None
            held='通过' if e['complete']else ('待复核'if e['short']and e['hold']is None else '未通过'if e.get('hold') is False else '—')
            path='求解中止'if e.get('partial')else '整程'
            fmt=lambda a:'—' if a is None else f'{a:.2f}'
            fields=[f'[{label}](记录/{t}/{path}.json)',held,'—'if e['active_pairs']is None else str(int(e['active_pairs'])),fmt(lo3),
                fmt(e.get('minimum_60_N')),fmt(max(e['grip_max'])),fmt(max(e['mean100'])),str(e['alarms'])]
        table.append('| '+' | '.join([t,k['lab'],k['supply'],f"{k['noise']:.2f}"]+fields)+' |')
    top=sum(x['short']for x in cases.values())
    closed=sum(x['complete']for x in cases.values())
    approved=[q for q in pairs if q['both_confirmed']]
    out=[f'# J599 满针装配 · {v} 地面与轨道独立试验','',
        f'原 L 系列条件中登记 {len(keys)} 次托盘起步。原生评分及 3 秒复核已通过 {top} 次。60 秒观察已通过 {closed} 次，{sum(x["short"] and x["hold"] is None for x in cases.values())} 次待复核。同来料、同测量条件在地面和轨道均通过 60 秒的有 {len(approved)} 对。','',
        '只列本版独立起步的试验，未启动的条件不计入分母。原条件的腕力白噪声标准差为 0.10 N，增噪试验为 0.20 N。原 L 任务中，1867 使用较宽的寻键和线束角程。','',
        '| 工况 | 场景 | 来料 | 噪声 N | 整程与 3 秒 | 60 秒 | 末承载对数 | 3 秒最低止口 N | 60 秒最低止口 N | 合力瞬时峰 N | 合力百毫秒峰 N | 保护次数 |',
        '|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|',*table,'',
        '## 各指接触力','',
        '下表以 F1 / F2 / F3 顺序给出整次轨迹各指各自的峰值。合力按矢量求和，各接触点法向力之和按正值累加，单点法向力取当步最大一处。三者取峰时刻可以不同。法兰接触单独判定。','',
        '| 工况 | 合力 N | 连续 100 ms 合力均值 N | 法向力之和 N | 单点法向力 N |','|---|---|---|---|---|']
    if (d/'独立供件结果.md').exists():
        out[2:2]=['[预留供件及复验](独立供件结果.md)单独计数。对照各场景请看[统一实跑表](统一实跑表.md)。','']
    for t,x in cases.items():
        if x.get('partial'):continue
        forces=read(d/'记录'/t/'指力口径.json')
        assert forces['evidence']==x['evidence']
        values=[x['grip_max'],x['mean100'],x['normal_sum_max'],x['single_point_max']]
        out.append(f'| [{t}](记录/{t}/指力口径.json) | '+' | '.join(' / '.join(f'{a:.2f}'for a in y)for y in values)+' |')
    out+=['','## 实际装载与离手证据','']
    for t,x in cases.items():
        if x.get('partial'):continue
        f=d/'记录'/t;e=read(f/'环境核对.json');z=read(f/'整程.json')
        if e['orbit']:
            assert e['field']['height_m']==400000
            brief=f"400 km 轨道旋转参考系，基座模拟扰动均方根 {e['field']['base_rms_micro_g']:.2f} μg"
        else:brief=f"地面工位，线束竖直加速度 {e['harness_gravity_m_s2']:.2f} m/s²"
        out.append(f"- [{t}](记录/{t}/环境核对.json)采用{brief}。线束峰值 {x['cable_peak_N']:.3f} N。")
        if x['short']:
            depart=read(f/'撤手观测.json');a,=x['eligibility']
            out.append(f"  - 实际交接深度 {z['handoff']:.3f} mm，环净转 {z['angle_deg']:.2f}°。终检[实测做功](记录/{t}/控制标尺.json) {a['work']*1000:.2f} mJ，要求超过 {a['required']*1000:.2f} mJ。")
            out.append(f"  - [撤手](记录/{t}/撤手观测.json)指令 {depart['command_mm']:.1f} mm，观测窗最小位移 {depart['minimum_mm']:.1f} mm。最后 3 秒手指接触 {z['hold']['hand_contact_steps']} 步。")
            if (f/'卸力法兰.json').is_file():
                side=read(f/'卸力法兰.json')
                assert side['official']==sha(f/'整程.json') and side['case']==t
                final,=[y for y in side['rows']if y['final']]
                margin=min(final['signed_min_mm'])
                label='至少 1.00' if margin>=1 else f'{margin:.4f}'
                out.append(f"  - [最终卸力窗口](记录/{t}/卸力法兰.json)内，采样姿态下手指与有限法兰的最小间距为{label} mm，负间距 {final['overlap_steps']} 步。整次记录的法兰接触条目数为 {z['fixture_count']}。")
            if x['hold']is not None:
                a=read(f/'保持60秒.json');y=a['summary']
                out.append(f"  - [离手观察](记录/{t}/保持60秒.json)回读 {a['matched']:,} 个重叠步。60 秒共 {y['total']:,} 步，异常 {y['bad_steps']} 步，牙面法向力合计最低 {y['low_thread_N']:.2f} N。")
        else:out.append(f"  - 原生结果为 `{x['original']}`，末深度 {x['body_final']:.4f} mm，止口力 {x['stop_final']:.2f} N。")
    out+=['','## 复核范围','',
        '使用 32 芯、550 mm 线束和 J599 S5-C 的 128 对接触件。轨道扰动为模拟输入。结果评估仿真中的机械装配，不代表实际飞行数据、实物扭矩标定或电气通断检验。','',
        f"整套程序摘要为 `{r['identity']}`。旋进程序、握压律和外环观测的组合摘要为 `{registered(v)}`。",'',
        '[逐次数据](同版整程.csv) · [程序登记](定版.json) · [场景矩阵](配对条件.json) · [跨版本记录](../跨环境整程.csv)','']
    report='\n'.join(out)
    for k in re.findall(r'\]\((.*?)\)',report):assert (d/k).is_file(),k
    (d/'双环境记录.md').write_text(report)
    print(v,len(keys),'3 s',top,'60 s',closed,'pairs',len(approved))
if __name__=='__main__':assert __debug__;page(sys.argv[1])
