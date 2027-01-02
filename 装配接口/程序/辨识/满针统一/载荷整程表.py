"""Verify native count, replay sensor clock and retain force semantics
in one page. Diagnostics cannot promote a trial or reject one."""
from 进度 import *
from 观测对照汇总 import summarize

def build(v):
    home=O/v
    table=read(home/'统一实跑表.json');menu=spec(v)
    assert table['code']==menu['root']
    ordered=table['main']
    assert table['primary_finished']==len(ordered) and not table['primary_pending']
    ids=[t for t in ordered if table['runs'][t]['sampled']]
    summarize(v,ids)
    clocks=read(home/'采样误差汇总.json')
    assert set(clocks['trials'])==set(ids)
    rows=[]
    for t in ids:
        p,g,o=paths(v,t);trial=table['runs'][t]
        truth=read(o/'指力口径.json');r=read(o/'旋进承载复核.json');s=read(o/'合力采样对照.json')
        assert r['grade']==trial['record']==sha(o/'整程.json') and r['program']==menu['root']
        assert r['physical']==truth['channels']['finish']['digest']
        assert r['steps']==sum(r['steps_by_finger_count']) and r['hz']==7680
        assert s['source']==sha(o/'指力口径.json')
        assert np.allclose(trial['peak_N'],truth['maximum_N']['resultant'],atol=1.e-5,rtol=0.)
        q=max(s['digits'],key=lambda y:y['peak_N'])
        assert abs(q['peak_N']-max(trial['peak_N']))<1.e-5
        rows.append(dict(t=t,scene=trial['lab'],supply=trial['scenario'].split('_')[0],
            peak=max(trial['peak_N']),finger=q['digit'],prior=q['prior_risk_N'][q['digit']-1],ms=q['at_peak_over_ms'],
            mean=max(trial['mean100_N']),normal=max(truth['maximum_N']['normal']),point=max(truth['maximum_N']['point']),
            at_peak=r['peak_step_contacts'],three=r['three_pct'],empty=r['zero']['total'],
            one=r['steps_by_finger_count'][1],longest_one_or_less=r['max_one']['longest'],
            longest_two_or_less=r['max_two']['longest'],alerts=trial['alerts'],ring_steps=r['steps'],
            normal_evidence=sha(o/'指力口径.json'),support_evidence=sha(o/'旋进承载复核.json')))
    peak=max(rows,key=lambda a:a['peak'])
    diagnostics=clocks['physical_segments']
    msg=['# '+v+' 原始测量条件下的三指载荷','',
       '本页单独检查整程载荷、旋进时的接触连续性与传感延迟。所有数据来自[同版表](统一实跑表.md)中已有完整物理记录的原始条件，未加入扰动、预留供件或短段。以下检查均不改变机械装配判据。','',
       '## 峰值出现时控制器知道多少','',
       '合力取同一指所有接触力矢量之和的模。百毫秒列取各指连续 100 ms 的最高平均合力。法向和将一指上全部接触点的法向载荷按正数相加，单点列只取其中最大一处。这些列的峰值可以发生在不同手指和时刻。','',
       '|供件与环境|峰值指|合力峰 N|100 ms 峰 N|法向和峰 N|单点法向峰 N|峰前最近估计 N|本次连续超 30 N 时长 ms|',
       '|---|---|---:|---:|---:|---:|---:|---:|']
    for a in rows:
        msg.append(f"|[{a['supply']} {a['scene']}](记录/{a['t']}/合力采样对照.json)|F{a['finger']}|"+
            '|'.join(f"{a[k]:.2f}" for k in ('peak','mean','normal','point','prior','ms'))+'|')
    msg+=['',f"全组最高合力为 {peak['peak']:.2f} N。旋进求解每秒 7,680 步，控制器接收每秒 240 包。表内峰前估计是同一根手指最近一次已送达的保护输入。瞬时峰还有可能出现在两次采样之间。30 N 用作载荷统计线。真实手指操作力需要针对指垫、力臂和传动实测。",'',
       '## 旋进时是否丢失抓持','',
       '沿用原生验收中标记为 6 的旋进动作，包含该动作的建压与制动。某指对螺套有正法向载荷，即算该指承载。只碰插头本体不计在内。0.1302 ms 约为一个积分步。下表的最长时间只统计一个连续区间。','',
       '|供件与环境|旋进步数|三指同时承载比例|仅一指总步数|零指总步数|至多一指最长 ms|少于三指最长 ms|合力峰时承载手指数|',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
    for a in rows:
        msg.append(f"|[{a['supply']} {a['scene']}](记录/{a['t']}/旋进承载复核.json)|{a['ring_steps']}|{a['three']:.3f}%|{a['one']}|{a['empty']}|{a['longest_one_or_less']/7.68:.3f}|{a['longest_two_or_less']/7.68:.3f}|{a['at_peak']}|")
    msg+=['', '短时载荷转移仍应保留在记录里。承载计数无法证明指垫无滑移，手掌和螺套的实际绕轴运动另由「腕功与滑移.py」计算。','',
       '## 同一段运动上的估计误差','',
       f"从每个传感包已送达的 43 个输入复算，{clocks['sensor_packets']:,} 包的原估计均与记录吻合。旋进中合力连续超过 30 N 共 {diagnostics['intervals']} 段，其中 {diagnostics['between_ticks']} 段处在相邻采样点之间，占超出总时长的 {diagnostics['no_tick_over_ms'] / max(diagnostics['sum_over_ms'],1.e-12):.2%}。按三根手指分别累计。",'',
       '各方案使用同一批历史数据，比较当下的单包估计与紧随其后的 32 个物理步。高载窗按单指峰值超过 30 N 统计。原有连续过载和即时保护仍独立生效，表中单包提前提示的次数不等于保护次数。','',
       '|估计量|高载窗|正确提示|误报|低估超过 3 N|高载平均绝对误差 N|',
       '|---|---:|---:|---:|---:|---:|']
    for label,d in zip(('原保护估计','快速公共扭矩','快速公共扭矩与腕力差分'),clocks['flags']):
        msg.append(f"|{label}|{d['exposures_over_30']}|{d['both']}|{d['false_flags']}|{d['under_by_3']}|{d['peak_mae']:.2f}|")
    msg+=['','[误差明细](采样误差汇总.json) · [逐次记录和源文件摘要](载荷整程表.json)','']
    write(home/'载荷整程表.json',dict(v=v,program=menu['root'],trials=rows,clock=sha(home/'采样误差汇总.json'),analysis=sha(Path(__file__)),scored=False))
    (home/'载荷整程表.md').write_text('\n'.join(msg))
if __name__=='__main__':assert __debug__;build(sys.argv[1])
