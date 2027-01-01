"""Write a short run sheet after integration. This module cannot command motion."""
import csv
import json
from math import degrees
import numpy as np

LABEL = {
    'GRASP_READY':'已抓取并搬运，尚未寻键',
    'STOP_GUARD':'测量或均载保护中止，未授权撤手',
    'CHECKPOINT':'入键段已结束，可从持件状态继续，未完成装配',
    'SEATED_AND_LOADED':'已抵实、松手并撤离，末三秒止口持续受力',
    'SEATED_THEN_RELAXED':'曾抵实并撤手，末三秒内止口反力有归零',
    'INCOMPLETE':'记录了撤手，装配复核未通过',
    'STOP_PICKUP':'取件或搬运中止',
    'STOP_ROUTE':'腕部路径或扭转行程不足',
    'STOP_KEY':'寻键或插入中止',
    'STOP_TRANSFER':'交接或旋入中止',
    'STOP_RELIEF':'卸载复核未通过，保留抓持',
    'STOP_UNRESOLVED':'开指复核存疑，停拧且未撤手',
    'STOP_ROTATION':'用完旋拧次数，未确认完成和撤手',
}
NOTE = {'TRANSPORT_GRIP_LOSS':'三指中的至少一指在连续采样窗内近乎无负载。',
        'no thread acquisition':'反转复探后仍连续失去进给，停止进一步加载。',
        'ARC_END':'已走完申请的搜索弧。需核对手内滑动、实际覆盖和线束行程。',
        'NO_PROGRESS':'试插无持续进给，检查阻挡或假入口。',
        'BLOCKED':'试插受阻，未据此认定找到了可用槽。',
        'no handoff':'持续支承未确认，仍握住本体。',
        'arm travel':'关节抵达模型行程边界。',
        'thread witness mismatch':'牙面交线与局部接触查询不一致，本次结果不能确认。',
        'unresolved thread penetration':'超出本次数值接触搜索范围，需复查接触求解。'}
STOP = {0:'走完该段', 3:'阻力复测后卸力', 4:'手部外退', 5:'受阻',
        6:'受阻后换抓', 8:'短程复测后卸力', 9:'再次外退后卸力'}


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def turns(root):
    # Error exits may not have produced a phase summary.
    fields = ['trajectory.csv.forces','trajectory.csv.ticks','phases.csv']
    if not all((root/k).is_file() and (root/k).stat().st_size for k in fields):
        return []
    with (root/fields[2]).open(encoding='utf-8',newline='') as f:
        phases=list(csv.DictReader(f))
    with (root/fields[0]).open(encoding='utf-8',newline='') as f:
        blocks=[b for b in csv.DictReader(f) if int(b['act'])==6]
    if not blocks:
        return []
    values=np.fromfile(root/fields[1], dtype='<f8').reshape(-1,29)
    table=['## 每一次旋转尝试','',
           '轴向正值表示向插座进给。手腕读数取该段首末反馈，螺母角与本体深度来自事后仿真状态。负角是反转。空手回腕不计入表内。','',
           '| 动作 | 指令 ° | 腕角 ° | 腕进给 mm | 螺母实转 ° | 本体末深 mm | 止口峰值 N | 结束原因 |',
           '|---:|---:|---:|---:|---:|---:|---:|---|']
    for b in blocks:
        i=int(b['index'])
        z=values[values[:,0]==i]
        if not len(z) or i>=len(phases):
            continue
        p=phases[i]
        phase=STOP.get(int(float(p['stop'])),p['stop'])
        spin=degrees(float(b['spin1'])-float(b['spin0']))
        table.append(f"| {i} | {float(p['turn_cmd']):.1f} | {degrees(z[0,7]-z[-1,7]):.1f} | "
                     f"{z[0,4]-z[-1,4]:.1f} | {spin:.2f} | {float(b['depth1']):.3f} | "
                     f"{float(b['max_stop']):.2f} | {phase} |")
    return table


def render(root):
    a=read(root/'input.json')
    r=read(root/'result.json')
    c,q=a['settings']['cell'],a['settings']['seek']
    scene=a['scene']
    kind=scene['mode'].split('_')[1]
    supply={'local':'±8°','edge':'±39°','uniform':'全周'}.get(kind,kind)
    code=r['outcome']
    first=('从旋拧动作检查点接续' if a['branch'] else '接续入键后的持件状态' if a['reuse']
           else '接续取件后的接近位' if a.get('from_grasp') else '从托盘开始')
    ans=[f"# L · {LABEL[code]}",'',
         f"场景 {scene['id']}　·　{'空间站 400 km 轨道系' if scene['mode'].startswith('iss_') else '地面带线'}　·　{supply}来料　·　{first}　·　`{code}`",'']
    if scene['mode'].startswith('iss_'):
        ans+=['地球引力 8.676 m/s²，与固定工位共同自由落体。按各运动体的位置和速度分别积分引力差、离心项、科里奥利项和合成基座扰动。','']
    wiring=read(root/'harness.json')
    ans+=[f"J35 共 128 个机械接触位置，本次有 {wiring['core_count']} 根出线，外径 {2*wiring['radius_mm']:.1f} mm。机械载荷组不等同于电气导通。",'']
    if 'reason' in r:
        ans.extend([f"{r['reason']}　{NOTE.get(r['reason'],'')}".strip(),''])
    if 'hold' in r:
        h,g=r['hold'],r['geometry']
        failed=[k for k,v in r['checks'].items() if not v]
        if failed:
            ans+=['**未通过的复核**　'+'、'.join(failed),'']
        ans+=[f"实际交接 **{r['handoff_mm']:.3f} mm**，{r['n_turns']} 段转动，"
              f"螺母净转 **{r['net_nut_deg']:.2f}°**，末深 **{r['final_depth_mm']:.4f} mm**。",'',
              f"撤手后 {h['steps']} 个积分步中，手指仍接触 {h['hand_contact_steps']} 步。"
              f"止口、螺纹各自的法向力总和最低为 {h['stop_normal_sum_N'][0]:.3f} 和 "
              f"{h['thread_normal_sum_N'][0]:.3f} N。受载组至少覆盖 {h['pin_sites_in_loaded_groups_min']} 个针位。",'',
              f"手与插座的间距下界 {g['min_gap_mm']:.3f} mm，整条线束包络余量 {g['cable_reserve_mm']:.3f} mm，"
              f"插头轴向累计滚转峰值 {r['cable_peak_deg']:.2f}°。余量不足时需复核干涉。",'']
    method=root/'finish/request.json'
    if method.exists():
        positions=read(method).get('corridor',{})
        if positions.get('observed'):
            how='护套曲面拟合' if positions['measurement']['method']=='tube' else '可见弯头扇区'
            ans.extend(["换抓采用"+how+f"，手的相对方位修正 {degrees(positions['parameters'][1]):.1f}°。",''])
    tests=root/'finish/trajectory.csv.preload'
    if tests.is_file():
        with tests.open()as fp: rows=list(csv.DictReader(fp))
        accepted=[q for q in rows if int(q['accepted'])]
        active=root/'finish/trajectory.csv.reserve'
        with active.open()as fp:issues=[w for w in csv.DictReader(fp)if int(w['active'])]
        rotation=sum(float(w['pulse_deg'])for w in issues)
        ans.append("三指根部全桥每 1 ms 更新。腕部六维力、霍尔位置和已发出的指令用于估计三指载荷。")
        with (root/'finish/trajectory.csv.events').open() as fp:
            warnings=[w for w in csv.DictReader(fp) if int(float(w['event']))>0]
        with (root/'finish/trajectory.csv.datum').open() as fp:
            rim=[w for w in csv.DictReader(fp) if int(w['success'])]
        ans.append(f"上缘触高取得有效读数 {len(rim)} 次，触发主动卸力 {len(warnings)} 次。")
        ans.append(f"开指复核 {len(rows)} 次，同抓带载检验 {len(issues)} 次，检验累计正转指令 {rotation:.2f}°。")
        if accepted:
            ans.append(f"放行时停转等效力臂 {float(accepted[0]['lever_mm']):.2f} mm。控制器不以此报告接头内部保持力的绝对值。")
        else:
            ans.append('尚未获得撤手证据。')
        dep=root/'finish/trajectory.csv.departure' 
        if dep.exists():
            with dep.open() as fp:g0=next(csv.DictReader(fp))
            ans.append('工具撤离观测 '+g0['observed']+'。该检查不测量接头内部载荷。')
        ans.append('')
    grip=read(root/'pickup/prefix.json')
    ans+=['## 工作条件','',
          f"导向 {q['guide_n']:g} N，轻压扫动 {q['seek_n']:g} N、{q['rate']:g}°/s。试插下限为 {max(q['try_n'],q['guide_n']):g} N，并根据悬空窗波动调整。"
          f"腕部输入 {q['input_hz']:g} Hz，附加力噪声标准差 {q['white_force']:g} N。",'',
          f"拟扫 ±{c['half_arc_deg']:g}°，旧口径下的插头滚转预算 ±{c['cable_turn_deg']:g}°，"
          +('有理线工装。' if scene['mode'].endswith('_dress') else '无理线工装。')
          +f"每指驱动上限 {min(3.888,c['finger_cap_nm']):g} N·m，单指合力按 30 N 复核。",'',
          '相机帧　'+('、'.join(i['name'] for i in grip['frames']) or '无')+'。控制器不读周向键角。','']
    start=root/'start/start.json'
    if start.exists():
        e=read(start)['log']
        ans+=['## 寻键与交接','',
              f"实际初始相位差 {e['initial_yaw']:+.2f}°。下列几何、接触与相位值只用于事后核查。",'']
        if e['swept_time']>0:
            ans+=[f"搜寻阶段累计 {e['swept_time']:.2f} 秒，仿真插头转角相对起点从 {e['angle_min']:+.2f}° "
                  f"至 {e['angle_max']:+.2f}°。按 0.1° 分格，共走过 {int(e['swept_bins'])} 格，"
                  f"其中 {int(e['pressed_bins'])} 格出现过轴向接触合力大于 0.01 N。该值只用于描述覆盖。",'']
        times=[(k,tag) for k,tag in [('first_touch_s','初次载荷信号'),('scan_start_s','开始寻键'),
              ('fall_at','卸力提示'),('declared','试插'),('stroke_at','三格进给'),
              ('clear_85_t','离线越肩复核')] if e[k]>=0]
        ans+=['从接近位起算，'+'，'.join(f"{tag} {e[k]:.2f} s" for k,tag in sorted(times,key=lambda x:e[x[0]]))+'。',''] if times else []
        ans+=[f"寻键段结束码 `{e['reason']}`，当时深度 {e['end_depth']:.3f} mm。",'']
    if 'hold' in r:
        text=('持续反力' if r['handoff_reason']=='reaction' else '名义行程')
        ans+=[f"控制器按{text}切换。名义交接目标 7.85 mm。腕部感到支承时，单凭腕力还无法定位到具体牙面。",'']
        if 'release_trace' in r:
            t=r['release_trace']
            if t['first_thread_s_from_open'] is not None:
                ans+=[f"以首次张指动作为零点，首个牙面正载时刻 {t['first_thread_s_from_open']:+.4f} s。"
                      f"张指期间，本体与指端、内外牙两处同时受力 {t['overlap_s']:.4f} s，"
                      f"两处均无正载 {t['neither_s']:.4f} s。导向面仍可能提供支承。",'',
                      f"这段动作中本体深度从 {t['depth_before_open_mm']:.3f} 变到 {t['depth_after_open_mm']:.3f} mm。",'']
    ans.extend(turns(root/'finish'))
    if 'motion' in r:
        d=r['motion']
        ans+=['','## 需由实物复核的量','',
              f"旋进阶段腕部模型原始合力峰值 {d['peak_later_sensor_N']:.2f} N，"
              f"合力矩峰值 {d['peak_later_sensor_Nm']:.2f} N·m。"
              f"牙面数值压入最大 {d['thread_penetration_mm']:.4f} mm。"
              f"旋转中三个指端在螺母上均无正载的积分步共 {d['no_ring_during_rotation_steps']} 步。",'']
    ans+=['','这是一份仿真记录。短时保持不能证明长期防松、独立针位电通断或实机安全。'
           '数字按显示位数取近似，原值见 [输入](input.json) 和 [结果](result.json)。','']
    return '\n'.join(ans)
