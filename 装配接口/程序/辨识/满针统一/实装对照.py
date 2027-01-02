"""Verify as-loaded arm/hand topology, actual cable records, orbital
excitation, as-operated solver, force metrics and frame provenance.
No controller, pressure solver, physics parameters or verdicts are changed."""
from 进度 import *
import mujoco as mj

def observe(v,t):
    p,g,o=paths(v,t);r=O/v/'帧核对'
    z=read(o/'整程.json');proof=read(o/'环境核对.json');id0=read(o/'登记.json')
    config=spec(v);setup=read(o/'五版实装核对.json')
    assert proof['complete_record'] and proof['source']==sha(o/'登记.json')==z['registered']
    assert z['record']==sha(p/'result.json')
    assert id0['program']==proof['program']==setup['root']==config['root']
    assert setup['model']==config['model'] and setup['pairs']==128 and setup['friction']==id0['task']['ring_grip_mu']
    solve=config['pressure_solver']
    assert setup['solver']==solve['mode'] and setup['pressure_used']==solve['assembled']==id0['contact']
    assert setup['pressure_published']==solve['base']
    assert setup['entry']==sha(p/'start/live.mjb')==read(p/'manifest.json')['start/live.mjb']
    model=mj.MjModel.from_binary_path(str(p/'start/live.mjb'))
    b=model.body('frozen_hand').id;w=model.body('iiwa_link_7').id
    assert int(model.body_parentid[b])==w and int(model.body_jntnum[b])==0
    assert int(model.body_weldid[w])==int(model.body_weldid[b])
    assert np.isfinite(model.body_mass[b])and model.body_mass[b]>0
    assert np.allclose(model.body_pos[b],[0.,0.,45.],rtol=0.,atol=1.e-8)
    assert np.array_equal(model.opt.gravity,proof['model_gravity_mm_s2'])
    arm=read(r/'手臂安装'/(t+'.json'));camera=read(r/'腕座视场'/(t+'.json'))
    mount=read(r/'腕座净空'/(t+'.json'));view=read(r/'显示回读'/(t+'.json'))
    assert mount['relative_dofs']==0 and not mount['unresolved']and camera['unresolved_exposures']==0
    assert arm['wrist']==mount['mount']==camera['mount'] and arm['frames']==view['frames']
    assert arm['rigid_error_mm']<1.e-8
    traj=read(r/'整程'/(t+'.json'));wire=traj['wire']
    assert wire['frames']==proof['recorded_harness_samples']==view['physical_frames']
    assert wire['clock_hz']==240 and wire['cores']==32 and wire['nodes']==33
    assert proof['cable_log']==wire['wire_record']
    assert max(abs(x-550.)for x in proof['cable_length_mm'])<1.e-6
    assert proof['orbit']==(id0['lab']=='轨道') and bool(proof['wire_flag'])==proof['orbit']
    if proof['orbit']:
        field=proof['field']
        assert field['samples']==wire['frames'] and field['height_m']==400000. and field['base_rms_micro_g']>0.
        assert proof['harness_gravity_m_s2']==0 and np.all(model.opt.gravity==0.)
    else:
        assert not proof['field'] and proof['harness_gravity_m_s2']==-9.81 and model.opt.gravity[2]==-9810.
    cable=read(o/'线束余量复查.json')
    assert cable['rod']==proof['cable_log'] and cable['source_unchanged']
    assert cable['original_lower_mm']==z['geometry']['cable_reserve_mm']
    force=read(o/'操作力量级.json')
    assert force['physics']==sha(o/'整程.json')and not force['hardware_qualification']
    assert force['order']=='F1 F2 F3' and force['nominal_cut_N']==15.
    segment=next(a for a in force['stages']if a['name']=='finish')
    details=[]
    for q in sorted(o.glob('换抓法兰-*.json')):
        x=read(q)
        assert not x['score']and x['control']==config['root']and x['origin']==sha(o/'整程.json')
        box=x['interval_enclosure']
        details.append(dict(first=x['start'],last=x['stop'],n=x['frame_count'],low=min(box['min_lower_bound_mm']),
              sample=min(x['sample_mm']),unresolved=sum(box['unresolved_steps']),peak=x['flange_peak_N'],data=sha(q)))
    empty=read(o/'无指旋转.json')
    assert empty['reader_only']and empty['trial']==sha(o/'登记.json')and empty['full_verdict']==z['original']
    assert empty['record']==read(p/'manifest.json')['finish/trajectory.csv.forces']
    best=empty['largest'];turns=empty['turn_deg']
    assert best['row1']-best['row0']==empty['zero_contact_rows']>0
    assert max(abs(a['spin_delta_deg'])for a in empty['windows'])==abs(best['spin_delta_deg'])
    coast=dict(first=best['first'],last=best['last'],s=best['seconds'],tooth_N=best['max_thread_normal_N'],
        angles=turns,evidence=sha(o/'无指旋转.json'))
    return dict(t=t,supply=id0['case'],scene=id0['lab'],source=setup['entry'],model=config['root'],motion=id0['motion'],
        free_window=coast,solver=solve['mode'],controller=id0['controller'],body=arm['model'],parent=model.body(w).name,offset=model.body_pos[b].tolist(),
        hand_base_mass_kg=float(model.body_mass[b]),relative_joints=int(model.body_jntnum[b]),viewer_fixed_error_mm=arm['rigid_error_mm'],
        mechanical_sha=sha(o/'五版实装核对.json'),environment_sha=sha(o/'环境核对.json'),display_sha=sha(r/'手臂安装'/(t+'.json')),
        arm_read=sha(r/'腕座净空'/(t+'.json')),frames=wire['frames'],nodes=wire['nodes'],cores=wire['cores'],
        base_micro_g=proof['field'].get('base_rms_micro_g'),length=proof['cable_length_mm'],wire_peak_N=proof['peak_wire_load_N'],
        wire_bound_mm=cable['original_lower_mm'],wire_tighter_mm=cable['tighter_lower_mm'],wire_limiter=cable['original_limiter'],
        flange_bound_mm=z['geometry']['min_gap_mm'],refinement=details,torque_Nm=force['actual_window_Nm'],
        single_point_equivalent_N=force['ideal_single_point_per_finger_N'],above_s=force['over_s'],
        peak1s_N=[a['max_mean_one_s_N']for a in segment['resultants']],force_sha=sha(o/'操作力量级.json'))

def build(v):
    home=O/v;table=read(home/'统一实跑表.json');items=table['main']
    assert len(items)==10 and all(table['runs'][t]['sampled']for t in items)
    data=[observe(v,t)for t in items]
    assert all(len(set(d[k]for d in data))==1 for k in ('solver','controller','motion','model','hand_base_mass_kg'))
    assert len([x for x in data if x['base_micro_g']is not None])==5
    solve=spec(v)['pressure_solver'];assert solve['mode']=='balance_after_limit'
    text=['# 实际加载的硬件、环境与数值设置','',
    '逐次核对五种原始供件在地面和微重力下的模型文件摘要、装配记录、动态线束记录、回放坐标及传感量。这里不改动[整程评分](统一实跑表.md)。','',
    '## 手与机械臂的连接','',
    '每次加载的 MuJoCo 模型中，手基座 frozen_hand 的直接父体是 iiwa_link_7。二者同属一个刚性组件，基座相对第七轴的原点偏移为 (0, 0, 45) mm，相对关节数为零。手指本身仍可运动。回放中的腕座补齐原来缺失的安装外形。逐帧姿态、离散净空和相机视场另行检查。腕座外观补全没有另外改写参与求解的惯量或碰撞响应，实物转接件的质量、紧固和公差没有台架标定。','',
    '## 环境与线束','',
    '地面模型的重力加速度为 9.81 m/s²。轨道模型在局部自由落体坐标系内运行，读取 400 km 轨道和残余加速度记录。两组都有 550 mm 的 32 芯线束，33 个节点。以下按每秒 240 个线束记录复核。腕座坐标与回放轨迹按各自时钟验证。','',
    '|来料与场景|线束记录数|线束载荷峰 N|线束原下界 mm|另算下界 mm|手指与法兰原下界 mm|',
    '|---|---:|---:|---:|---:|---:|']
    key=lambda z:z['supply'].split('_')[0]+' '+z['scene']
    for x in data:
        text.append(f"|[{key(x)}](记录/{x['t']}/环境核对.json)|{x['frames']}|{x['wire_peak_N']:.3f}|{x['wire_bound_mm']:.6f}|{x['wire_tighter_mm']:.4f}|{x['flange_bound_mm']:.6f}|")
    text+=['','原下界包含离散误差预算。另算下界来自同一线束轨迹的包围盒复核，没有替换验收值。下表只列做了原积分步复核的局部指节窗口。在相邻采样点之间，另扣除对应几何运动包围量。它仅在该运动假设下成立，不能外推至整个周期或实际加工误差。','',
     '|来料与场景|动作范围|积分位姿数|最近采样 mm|区间保守下界 mm|未判定步数|',
     '|---|---|---:|---:|---:|---:|']
    for x in data:
        for a in x['refinement']:
            text.append(f"|[{key(x)}](记录/{x['t']}/换抓法兰-{a['first']}-{a['last']}.json)|{a['first']}–{a['last']}|{a['n']}|{a['sample']:.6f}|{a['low']:.6f}|{a['unresolved']}|")
    text+=['','## 持续受力与传矩','',
     '15 N 来自 R5 手册的指尖最大操作力。仿真中的接触量为多处接触的合力。下表列出这个量超过 15 N 的累计时间，便于判断高载持续多久。不能由此认定实机安全，也不能将这个对照值当成力传感器标定。传矩是整次交接后在同一 100 ms 内三指实际接触力矩之和的最高均值。','',
     '|来料与场景|F1 / F2 / F3 超过 15 N 的累计秒数|交接后最高 1 秒均值 N|三指传矩 100 ms 峰 N·m|',
     '|---|---:|---:|---:|']
    for x in data:
        row=' / '.join('%.2f'%a for a in x['above_s'])
        text.append(f"|[{key(x)}](记录/{x['t']}/操作力量级.json)|{row}|{max(x['peak1s_N']):.2f}|{x['torque_Nm']:.3f}|")
    text+=['','## 手指不接触时，螺套也可能转动','',
        '在每次轨迹里找出完全没有手指接触的连续完整动作，选螺套相对本体净转角绝对值最大的一段。逐步回读三指合力，并按位姿分开计算螺套和本体相对插座的角度。从电缆侧向座看，正号为顺时针。这些时段可能位于前段换抓或最终撤离。','',
        '|来料与场景|动作|持续 s|环对本体 °|环对座 °|本体对座 °|该段最大螺纹法向力 N|',
        '|---|---|---:|---:|---:|---:|---:|']
    for x in data:
        a=x['free_window'];row=' | '.join(f'{k:+.4f}'for k in a['angles'])
        text.append(f"|[{key(x)}](记录/{x['t']}/无指旋转.json)|{a['first']}–{a['last']}|{a['s']:.3f}|{row}|{a['tooth_N']:.4f}|")
    text+=['','间隙内没有单独指定恒定的空转阻力，离手角速度与牙面接触都可能影响结果。无指时的转角不能计作手指主动传矩。满针轨道环境的自由运动尚无实物标定。无针样件由人反向驱动的约 60° 轻转也不能用作这里的标定。']
    text+=['','## 压力求解的版本','',
      '十次都用 S5-C 满针模型和同一个压力求解器修正。相对发布版，内层迭代前 640 次保持原步骤。若还没有达到原残差要求，先对现有速度约束校正平衡再继续迭代，总次数上限为 4,096，压力残差要求仍为 0.00001 N。该差异在试验前登记，材料、接触系数与物理时间步保持一致。没有根据是否完成装配选择求解器。','',
      '[已登记的数值差异](数值求解差异.patch) · [实装与观测摘要](实装对照.json)','']
    write(home/'实装对照.json',dict(v=v,primary=items,rows=data,analysis=sha(Path(__file__)),scored=False,
       solver=solve,patch=sha(home/'数值求解差异.patch')))
    (home/'实装对照.md').write_text('\n'.join(text))
    print('matched',len(data),'cable samples',sum(x['frames']for x in data),'flange audits',sum(len(x['refinement'])for x in data))
if __name__=='__main__':assert __debug__;build(sys.argv[1])
