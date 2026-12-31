"""Concise Chinese report and portable hash checks for the five jobs."""
from 数据汇读 import *
def fmt(x,n=2):
    if x is None:return '—'
    return f'{x:.{n}f}'
def rel(n):return ('下降'if n<0 else '上升'if n>0 else '持平')+(f' {abs(n):.1f}%'if n else '')
def textrow(s):return ' | '+' | '.join(str(a)for a in s)+' |'
def readings(row):return ' / '.join(fmt(x) for x in row)
def stress(v):
    d=OUT/'残差换相'/v
    seq=read(d/'设计.json');logs=[]
    assert seq['reference']==sha(BASE.parent/v/'统一登记.json')and seq['driver']==sha(HERE/'残差换相.py')
    assert seq['six_col_offset']*2==seq['samples']and seq['original']!=seq['alternate']
    for e in seq['inputs']:
        a=read(d/'复验'/(e['name']+'.json'))
        assert a['source']==sha(d/'设计.json')and not a['score']and a['shifted']==seq['alternate']
        assert a['plan']==e and a['control']==e['lib'] and a['new_signal']!=a['base_signal']and a['first_packet_difference']>0
        plan=read(BASE.parent/v/'统一登记.json')
        ref=OUT/'短段核对'/plan['name']/(e['name']+'.json')
        sample=read(ref)
        assert sha(ref)==e['reference'] and sample['motion_digest']==plan['controller_delta']
        assert sample['program']==e['lib'] and not sample['score']
        assert sample['station']==e['station']
        permit=a['proof']['permitted']
        assert bool(permit)==any(x['actual_permit']for x in a['evidence']['data'])
        if a['three_second_hold']:assert permit and not a['released_before_load']
        logs.append(dict(a,ref_peak=max(sample['max_N']),ref_permit=sample['sole_permit'],ref_hold=sample['terminal_observed']))
    assert len(logs)==len(seq['inputs'])>=6 and sum(int(q['primary'])for q in logs)==5
    return logs
def main(v):
    r=collect(v);top=BASE.parent/v;d=r['overall']
    runs=[x['live']for x in r['cases']];b=d['prior'];a=d['live'];c=d['change_percent']
    p=read(top/'本机包回读.json')
    stress_cases=stress(v)
    new=sum(int(x['three_second_hold'])for x in stress_cases if x['primary'])
    wrong=sum(int(x['released_before_load'])for x in stress_cases)
    primary=[u for u in runs if u['held']]
    assert all(z['fixture_steps']==0 for z in primary)
    msg=[f'# J599 地面装配 · {v} 五组同版复核','',
         f"五组中有 **{a['held']} 组完成无针机械装配并保持 60 秒**，旧版 V10 同一组输入为 {b['held']} 组。各组均从带线插头在托盘上的状态启动。旧版失败轨迹只用于复核和短段开发。正式计数只取 {v} 的独立整程。",'',
         f"最高单指瞬时合力由 {fmt(b['any_peak_N'])} 变为 {fmt(a['any_peak_N'])} N，{rel(c['any_peak_N'])}。五组峰值均值从 {fmt(b['average_peak_N'])} 变为 {fmt(a['average_peak_N'])} N。100 ms 滑动均值的最高值由 {fmt(b['any_mean100_N'])} 变为 {fmt(a['any_mean100_N'])} N，{rel(c['any_mean100_N'])}。",'',
         '[交互核验页](五组验证.html)　[逐指 CSV](五组逐例.csv)　[源码差异](运行差异.patch)　[控制登记](统一登记.json)　[实际输入](实参.json)','',
         '## 从托盘到离手','',
         f'| 工况 | {v} 机械结果 | V10 瞬时 N | {v} 的 F1 / F2 / F3 瞬时 N | {v} 最高 100 ms 均值 N | 保护次数 | 止口最小 N | 牙面最小 N |',
         '|---|---|---:|---:|---:|---:|---:|---:|']
    for case in r['cases']:
        x=case['live'];y=case['prior'];w=x['reactions']or{}
        msg.append(textrow([f"[{case['title']}](地面/整程/{case['tag']}.json)",'保持 60 s'if x['held']else '未完成',
              fmt(max(y['peak_N'][0])),readings(x['peak_N'][0]),fmt(max(x['peak_N'][3])),x['alarm'],fmt(w.get('low_stop_N')),fmt(w.get('low_thread_N'))]).lstrip())
    msg+=['','### 与旧版的逐组代价比较','',
          '带箭头的单元格先列 V10，再列当前结果。瞬时变化以每组最高的那根手指计算。计时从托盘开始，到原记录的末 3 秒或提前中止处结束。额外 57 秒的验证时间单列，不算入操作用时。','',
          '| 工况 | 最高瞬时变化 N | 最高 100 ms 均值 N | 超 30 N 合计 ms | 主旋次数 | 操作用时 s |',
          '|---|---:|---:|---:|---:|---:|']
    for case in r['cases']:
        before=case['prior'];after=case['live']
        def values(getter,decimals=2):
            return ' → '.join(fmt(getter(z),decimals)for z in (before,after))
        change=max(after['peak_N'][0])-max(before['peak_N'][0])
        msg.append(textrow([case['title'],f'{change:+.2f}',values(lambda z:max(z['peak_N'][3])),
            values(lambda z:1000*z['seconds_over'],1),values(lambda z:z['motion_slices'],0),
            values(lambda z:z['seconds'],1)]).lstrip())
    rising=[k['title']for k in r['cases']if max(k['live']['peak_N'][0])>max(k['prior']['peak_N'][0])]
    sustained=[k['title']for k in r['cases']if max(k['live']['peak_N'][3])>max(k['prior']['peak_N'][3])]
    if rising:msg+=['','瞬时峰上升的组为 '+'、'.join(rising)+'。']
    if sustained:msg+=['','100 ms 均值峰上升的组为 '+'、'.join(sustained)+'。']
    msg+=['',f"任一指超过 30 N 的时长，按每个积分步对三指取并集后在五组间求和，V10 为 {fmt(b['time_above30_s']*1000,1)} ms，{v} 为 {fmt(a['time_above30_s']*1000,1)} ms。30 N 是观察参考。整程是否合格按原机械判据判断。对照中的中止轨迹只覆盖中止前。",'',
          '止口与牙面数据分别取整个 60 秒的最低值，两者不要求出现在同一时刻。先核对原末 3 秒，再从同一试验撤手状态复演，8 路原始流一致后延长 57 秒。每条通过的试验均核对 460,800 个物理步的承载、手指脱离和线束接触。','',
          '## 统一控制与旧版差异','',
          '原控制在不同握持之间传递许可，可能在真实止口已经承载后继续重复压紧。新控制将主旋、受限复探、卸载和静稳确认放进同一抓。旧的滞停记录必须服从刚收到的轴向进给。主旋按腕部负载限制速度指令，复探不额外加紧。只有本抓传力、做功、卸载和双机观测都符合条件才允许最终撤离。','',
          '控制依据腕力矩、编码器和指根电桥。以空座标定和量化关节角预估视野，只在开手并抬离后转向扇区中心。相机负责否决。1.028 N·m 是无手、无线束同轴台架的仿真参考。实际腕功可包含相对滑动，无法单独证明抵肩。止口、工作牙、螺套实转和本体真深度均在试后核查。','',
          f"相比 V10，直接改动的运行文件为 {'、'.join(r['patch'])}。五组加载同一执行库 `{r['library']}` 和 489 项动作表。场景改变来料和测量扰动，任务预算只允许寻键半宽、线束扭转范围与寻键时限不同。每组和旧版同来料的 13 份抓取与寻键文件逐字节一致，另 4 份仅运行用时或其关联校验值不同。独立解压核对 {p['sources']} 份源文件，{len(p['bin'])} 个重编译文件与登记一致。",'',
          '| 工况 | 旋转段数 | 整程模拟秒 | 许可动作 | 最低有效腕矩裕量 mN·m | 100 ms 最大同窗传矩 N·m | 几何 / 摩擦 N·m | 最大轴向漂移 μm |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in r['cases']:
        x=row['live'];record=next((a for a in x['torque'] if a['approved']),{})
        g=x['released']
        msg.append(textrow([row['title'],x['motion_slices'],fmt(x['seconds'],1),x['issued']or'—',
             fmt(1000*g['constant_tare_headroom_Nm']if g else None,2),fmt(record.get('moment_Nm'),3),
             fmt(record.get('from_normal_Nm'),3)+' / '+fmt(record.get('from_friction_Nm'),3),
             fmt((x['reactions']or{}).get('max_abs_um'),3)]).lstrip())
    msg+=['','腕矩裕量指在轨迹不变时，去皮量增加到使 50 ms 峰、运动段扭矩、腕功三个条件中任一项不再满足的最小增量。传矩在获准撤手的同一抓内对三指合成后取最高 100 ms 均值，分项使用完全相同的时间窗。闭指电机力矩没有相加到环上。','',
          '## 数值复核与敏感性','',
          '两个窗口在同一正式轨迹中分别按瞬时和持续峰选出。先重放至峰前并逐字节核对，再保持电机目标和时长，单独细分积分步。局部细化用于揭示跳变和步长敏感性。它不会替换正式成绩，也不能给出实机峰值上界。']
    from 峰窗对照 import lines as refined_summary
    msg+=refined_summary(v)
    msg+=['','### 传感残差换相','',
          f'额外检验沿用已登记的短段起点与同一短段执行库，将未来六维测量残差整体循环移位半个记录周期。五条末段中 {new} 条完成 3 秒保持，另含 {len(stress_cases)-5} 条提前结束的边界对照。所有片段共发现 {wrong} 次开手窗口没有持续承载却已获得撤离许可。局部片段没有加入整程统计。','',
          '下面的动作编号和单指峰值各列两项，依次为原短段和残差换相短段。每一对的输入历史、起点与力学模型相同。移位改变测量噪声出现的时刻，可能改变后续换抓。','',
          '| 短段 | 许可开手动作 | 单指峰值 N | 复验最高 100 ms N | 复验末深度 mm | 复验末止口 N | 复验 3 秒保持 |','|---|---:|---:|---:|---:|---:|---|']
    for k in stress_cases:
        permission=(k['proof']['permitted']or{}).get('open')
        result='保持'if k['three_second_hold']else '未撤手' if not permission else '未保持'
        msg.append(textrow([k['plan']['name'],str(k['ref_permit']or'—')+' / '+str(permission or'—'),
             readings([k['ref_peak'],max(k['peak_N'])]),fmt(max(k['mean100_N'])),fmt(k['end_depth_mm'],4),fmt(k['end_stop_N']),result]).lstrip())
    images=[i for a in runs for i in a['privacy']]
    if images:
        msg+=['',f"共 {len(images)} 对原始同步图像。在相同原始帧上轮流移除任一台相机，所有缺帧试验均被否决。纯估计在本机重复七次的最大用时 {max(i['estimate_max_s'] for i in images):.3f} s，视野规划最大用时 {max(i['planner_s']for i in images):.3f} s。包含仿真渲染的同步回调最大用时 {max(i['capture_and_render_s']for i in images):.3f} s。同步计算期间仿真时钟暂停。真实相机的曝光、传输、超时处理与控制时限需实测。"]
    if 'control/load_guard.hpp'in r['patch']:
        msg+=['','## 测量时序','',
              '进入同一抓的受载复探时，保持霍尔指令差和桥矩估计的 45 ms 滤波历史连续。每个时刻只采用一组 12 包腕矩均值。近 24 包的指令和腕角均正转至少 0.20° 时，使用同一传感器已送达的原始量化数据，否则使用低通量。控制包为 240 Hz，24 包首末相隔约 95.83 ms。连续 12 包取自同一条有时间相关性的传感器记录。腕转不能证明螺套实转。保护器的阈值、连续计时、退让和退出条件仍按原规则执行。']
    reg=read(top/'统一登记.json')
    if reg.get('proof_measure')=='stroke_work':
        msg+=['','## 三指协同和放行','',
              '腕部负载增大或任一指风险上升时，主旋降速。指令中每个正向闭指增量同步缩小，负向卸力保留。三指都要有承载证据。估算传矩能力时允许贡献不同，单指最多计入一半。估算只决定是否试探，指面打滑仍可能使实际传矩下降。','',
              '同一抓内，用扣除空载基准的腕矩和实际腕角增量计算有符号功，回弹会扣掉一部分正功。按原 0.55 N·m 参考、三倍噪声和 0.20° 裕量检查整段功，中段另外检查正向反力与高于噪声的正扭矩。原先重复要求中段时间均值也跨过整段工作参考的逻辑已撤下。独立的测矩峰、静稳、卸载和双相机检查仍保留。','',
              '[同起点控制对照](../../../程序/辨识/统一闭环/测矩与牵引.md) 记录了这些选择的依据。']
        from 台架同窗反证 import audit as compare_marker
        trial=compare_marker()
        x=trial['live'];y=trial['test']
        msg+=['',f"在此前 {x['attempts']} 条固定复探记录上，保持原噪声裕量与做功逻辑，采用台架 50 ms 均值 {fmt(y['reference_Nm'],3)} N·m，会把 {x['without_load']} 个开手未连续承载的动作中的 {len(y['admitted_without_load'])} 个交给双相机检查。在用参考交给相机的是 {len(x['admitted_without_load'])} 个。这是历史信号的回查，不能推断实际撤手次数。"]
    if v=='G14':
        from 起扣与交接 import explain
        msg+=explain(v)
        msg+=['','## 腕座与动态线束','',
              '下表按独立完整来料分别检查。手座间隙为手与插座的距离下界。线束原始余量包括非相邻段自距的粗包络，单独再用逐段距离和运动界回查自距。复查值只对应线束本身，不能当作手与线束的距离。任务允许的扭转范围和线束实际扭转也与螺母累计转角分开。','',
              '| 工况 | 腕座相对自由度 | 手座间隙 mm | 线束实际最大 / 允许 ° | 原包络下界 mm | 限制项 | 复查非相邻自距下界 mm | 手线交叠记录 |',
              '|---|---:|---:|---:|---:|---|---:|---:|']
        for case in r['cases']:
            x=case['live'];name=case['tag'];f=name+'.json';q=top/'地面'
            line=read(q/'线束自距'/f);scene_readout=read(q/'整程'/f);wire=x['drive']
            assert line['original_all_lower_mm']==x['cable_clear'] and line['original_limiting']==scene_readout['clearance']['limiting']
            assert line['self_distance']['unresolved_intervals']==0
            msg.append(textrow([f"[{case['title']}](地面/线束自距/{f})",x['support'],fmt(x['flange_clear'],3),
                readings([wire['final_peak_deg'],wire['limit_deg']]),fmt(x['cable_clear'],6),
                '自距'if line['original_limiting']=='self'else line['original_limiting'],
                fmt(line['self_distance']['physical_envelope_lower_mm'],3),scene_readout['hand_cable']['交叠记录数']]).lstrip())
        msg+=['',f"回放中固定安装的相对变换误差最大为 {max(x['arms']for x in runs):.2e} mm。这一量反映仿真中的刚性连接，无法代替真实转接件的加工公差和刚度。"]
    if reg.get('charge')=='increment':
        msg+=['','## 正向压紧指令复核','',
          '对每个已收到的控制包，使用当时实际的历史指令，独立重算本次限速前的手指命令。仅统计允许联动的正转窗口。表内减少量是正向增量逐包求和，单位为毫弧度。它不能当作最终角度差或避开的实际接触力。','',
          '| 工况 | 复算包数 | 联动改变包数 | 减少的 F1 / F2 / F3 正增量 mrad | 被削弱的卸力指令 | 被改的保护指令 |',
          '|---|---:|---:|---:|---:|---:|']
        for case in r['cases']:
            key=case['tag'];src='地面/压紧回读/'+key+'.json';q=read(top/src)
            msg.append(textrow([f"[{case['title']}]({src})",q['inputs'],q['modified_packets'],readings(q['F123_removed_mrad']),q['changed_relief'],q['changed_guard']]).lstrip())
    if v=='G14':
        from 传感偏差 import rows as offset_rows
        msg+=offset_rows(v)
        from 片段外推 import audit as prediction
        msg+=['','## 早期片段与独立整程的对应','',
             '对同一来料第一次上部握持的主旋动作，从正式轨迹中按原物理步偏移截取等长记录。逐字节核对 4 路数据，包括控制输出与保护、传感信号、螺纹接触和指力。记录的终点为原片段的结束步，60 秒延长窗另查。没有将任何片段接入正式运行。','',
             '| 工况 | 片段规则 | 主旋动作 | 起点相同 | 片段物理步 | 一致记录 |',
             '|---|---|---:|---|---:|---:|']
        for case in r['cases']:
            name=case['tag'];z=prediction(v,name);eq=z['actual_station']==z['preview_station']
            matches=sum(w['identical'] for w in z['channels'].values())
            method='整段做功'if z['version']=='stroke'else'额外检查中段均值'
            msg.append(textrow([f"[{case['title']}](地面/片段外推/{name}.json)",method,z['turn'],
                        '是'if eq else '否',f"{z['num_steps']:,}",f"{matches} / 4"]).lstrip())
        msg+=['','三条早期对照还要求中段时间均值跨越整段工作参考。对应记录未发现会因这一差异而改变的指令。所有正式轨迹均使用同一套整段做功控制。详见[短段结果](短段结果.md)。']
    if (top/'冷编译比对.json').exists():
        msg+=['','G13 预跑在寻键后、首次主旋之前终止。加载器按新缓存名生成了两份内容重复的库。G14 启动前从源码生成全部依赖并重新登记，控制算法、传感输入和参数未变。[比对记录](冷编译比对.json) 列出 6 个产物的逐字节核验。预跑不计分。']
    msg+=['','## 适用范围' ,'',
          '五组都已用于开发。相同的控制代码跨这五组工作的证据不能换算为未知分布的通过率。仿真为 1g 地面实验室、J599 S3.0 A、插头未装针且插座无金属接触件、32 芯等效线束。实物插座状态未确认，样件摩擦、密封与约 60° 换向空程仍需标定。结果不覆盖 B、有针 C、TE、在轨或真实硬件。','',
          '原 L 满针评分器、接触模型、硬件限制与保护逻辑未改动。无针 A 缺少 128 对接触件，即使机械完成，原评分仍为 INCOMPLETE。单握许可是本次控制算法的变化，与事后机械验收分开记录。','']
    path=top/'结果.md';path.write_text('\n'.join(msg))
    print(path.name,a['held'],'main trials,',new,'challenged terminal slices')
if __name__=='__main__':assert __debug__;main(sys.argv[1])
