"""Re-read local evidence. Agreement with a proposed numerical target is
independent of solver consistency or a user's qualitative observation."""
from pathlib import Path
import argparse,hashlib,csv,json,math
import numpy as np
r=Path(__file__).resolve().parents[1];v=r/'验证'
import sys
sys.path.insert(0,str(r/'检验'))
from 空间边界 import archived,verify
def js(key):return json.loads((v/key).read_text())
def ls(key):
 with (v/key).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def digest(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=float)+'\n')
def save(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='')as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def group(seq,**keys):return [x for x in seq if all(x[k]==u for k,u in keys.items())]
def exactly(seq,**keys):
 x=group(seq,**keys);assert len(x)==1,(keys,len(x))
 return x[0]
def view(k,v):return ' / '.join(f"{q[k]:.2f}"for q in v)
def run(out):
 out.mkdir(exist_ok=True,parents=True)
 spec=js('../模型/spec.json');mark=js('../样件记录.json');S=spec['shell'];cam=spec['ratchet']
 assert mark['sample_state']=='A' and spec['observation']['sample_state']=='A'
 assert cam['period_deg']==90. and cam['count']==4 and cam['pre']==0.
 assert not spec['release']['hardware_calibrated']and not spec['release']['robot_validation']
 assert len(ls('../模型/contacts.csv'))==128
 asm={k:js('../装配/'+k+'/model_provenance.json')for k in 'ABC'}
 motions={k:js('三维/'+k+'_7680_读数.json')for k in 'ABC'}
 full={k:js('同轴/'+k+'_同轴.json')for k in 'ABC'}
 geo=js('几何/交付核查.json')
 grip=js('抓持/装配表面.json');positions=js('抓持/旧姿态复核.json')
 assert all('order_sensitive'in x for x in positions['summary'])
 evidence=ls('同轴/T2至T7.csv');data=ls('同轴/单插头/双向整圈.csv')
 forward=ls('同轴/机构/机构.csv');steps=ls('同轴/步长/整程.csv');axial=ls('同轴/中段/换向.csv')
 static=ls('力学/抵肩前量级.csv');summary=ls('同驱动对照/保持两秒.csv')
 leak=js('三维换向/实牙换向.json');separate=ls('退出/端面与退出.csv')
 geometry=js('几何/装拆路径与干涉.json')['summary']
 assert geometry['checks']==geometry['negative_controls']+geometry['positive_controls']
 assert geometry['max_allowed_pose_overlap_mm3']<1e-6 and geometry['min_positive_overlap_mm3']>1e-4
 assert len(separate)==5 and len(summary)>=5
 # Coarse 3840Hz grid is retained even if the withdrawal fails.
 allres=[];formats=[]
 for source_files in [js('单插头三维/单插头.json')['source']]+[js(f'插芯/{key}_插芯.json')['sha256']for key in 'ABC']:
    for filename,digest0 in source_files.items():assert digest(r/filename)==digest0,filename
 for filename,digest0 in js('图像/曲线来源.json').items():assert digest(r/filename)==digest0,filename
 for k in 'ABC':
    datafile=r/'装配'/k;card=asm[k];verify(k)
    assert card['target']==k and card['metal_pairs']==(128 if k=='C'else 0)
    assert card['law']['config']==digest(r/'模型/spec.json')
    assert card['definition_sha256']==digest(r/'模型/parts.json')
    for file,x in card['diff'].items():
        assert archived(datafile/file,x['output']),(k,file)
        assert not file.startswith('control/')
    assert digest(r/card['assembly_step'])==card['assembly_sha256']
    assert digest(r/card['glb'])==card['glb_sha256']
    assert motions[k]['key']==k and motions[k]['held']and len(motions[k]['limits'])==(2 if k=='C'else 1)
    assert card['solver']['thread_quadrature_sectors']==48 and card['solver']['nuserdata']==1016
    assert card['collar_ownership']=='ring'and card['collar_parts']==28
    assert not card['retested_arm_complete']
    for field,kind in [('mu_thread',.12),('mu_pad_nominal',.45),('mu_cam',.16),('mu_bearing',.10),('mu_shield',.18)]:
        assert spec['mechanics'][field]==card['law']['material'][field]==kind
    q=js('三维/'+k+'_联编.json');replay=js('三维/'+k+'_连续性.json')
    assert q['userdata']==1016 and all(x['loaded']and x['compiled']for x in q['targets'].values())
    for fname,val in q['input_sha'].items():assert archived(datafile/fname,val)
    assert replay['fields']==108 and replay['match_final_state']and replay['match_all_samples']and replay['match_history']
    test=exactly(grip,config=k);assert test['model']==digest(datafile/'data/grasp.xml')and test['compiled_collar_patches']==28
    assert test['max_matrix_error']<1e-9 and test['sleeve']['relative_tensor']<1e-6
    fc=js(f'几何/{k}_FreeCAD.json');bl=js(f'几何/{k}_Blender.json');g=geo['builds'][k]
    assert fc['valid']and fc['solids']==g['solids']and digest(r/'总装'/fc['asset'])==fc['sha256']
    assert digest(r/'总装'/bl['asset'])==bl['source']and bl['glb']==card['glb_sha256']
    assert bl['animated']and len(bl['frames'])==6 and bl['instances']==g['glb_instances']
    assert max(abs(fc['volume_relative_error']),abs(g['step_rel']),abs(g['glb_mesh_rel']),abs(bl['relative_difference']))<1e-6
    formats.append(dict(case=k,solids=g['solids'],glb_instances=g['glb_instances'],step_reference=g['step_rel'],
        fc_reference=fc['volume_relative_error'],glb_tessellated_reference=g['glb_mesh_rel'],glb_step=g['glb_step_rel'],
        blender_glb=bl['relative_difference'],blender_checked_frames=len(bl['frames']),cross_format_at_1ppm=abs(g['glb_step_rel'])<1e-6))
    u=motions[k];c=full[k];gauge=exactly(static,case=k)
    h=exactly(summary,case=k,drive='自由');sp=exactly(separate,case=k,hz='7680')
    weight=geo['builds'][k];f15=exactly(u['limits'],cap_Nm=1.5)
    allres.append(dict(case=k,plug_g=weight['plug_g'],receptacle_g=weight['socket_g'],active_pairs=int(u['min_hold_pairs']),
       force_gauge_N=float(gauge['force_N']),equivalent_Nm=float(gauge['sum_Nm']),coax_before_stop_Nm=c['preseat_peak_Nm'],
       spatial_before_stop_Nm=u['preseat_Nm'],spatial_postload_Nm=u['after_stop_Nm'],release_peak_Nm=u['start_peak_Nm'],
       hold_230ms_N=u['min_hold_shoulder_N'],hold_2s_N=float(h['min_2s_N']),limit150_stop_window_N=f15['min_hold_seat_N'],
       limit150_max_depth_mm=f15['max_mm'],limit150_held=f15['held'],turning_ramps=len(u['forward_ramps']),unwinding_ramps=len(u['loaded_rear']),
       unwind_lows=len(u['unwind_low']),low_on_ramp=sum(x['on_ramp']for x in u['unwind_low']),loaded_deg=view('from_deg',u['loaded_rear']),
       peak_Nm=view('peak_drive_Nm',u['loaded_rear']),near_stop_ms=view('old_dwell_ms',u['loaded_rear']),exit_datum=u['exited'],
       exit_clear=sp['whole_rim_and_no_load_at_end'],exit_after_extra=sp['extra_whole_rim_and_no_load'],original_tail_clear=js(f'退出/{k}_7680_原驱动.json')['final_clear']))
 gates=[]
 def add(code,criterion,value,result,path):
    gates.append(dict(id=code,criterion=criterion,reading=value,agreement='符合'if result is True else'有差异'if result is False else'证据边界',evidence=path))
 add('T1','装入及压入正反检具',f"{geometry['negative_controls']} 组无交叠，{geometry['positive_controls']} 组压入有响应。另有 {geo['interface_boolean_checks']} 组接口实体布尔。",True,'几何/交付核查.json')
 d=ls('几何/装拆尺寸链.csv');gap=float(d[0]['value_mm'])
 add('T1','内牙越前肩全程至少 0.14 mm',f'{gap:.4f} mm。附件同时指定的两处半径之差小于建议下限。',gap>=.14,'几何/装拆尺寸链.csv')
 for F,test in [('0','T2'),('5','T3'),('-3','T3'),('-25','T4')]:
    u=group(data,hz='128000',force_N=F);assert len(u)==2
    a=max(float(x['drive_peak_Nm'])for x in u);b=max(float(x['reaction_peak_Nm'])for x in u)
    counts=[int(x['dwell_count'])for x in u];criterion=(counts==([4,4]if F=='-25'else[0,0]))
    if F=='0':criterion=criterion and b<.01
    if F=='-25':criterion=criterion and all(int(x['loaded_lobes'])==4 for x in u)
    add(test,'单插头 '+F+' N，顺 / 逆近停',f"{counts[0]} / {counts[1]} 次。驱动峰 {a:.5f}、接触反矩峰 {b:.5f} N·m。",criterion,'同轴/单插头/双向整圈.csv')
    if F=='-3':add(test,'轻拉峰值小于 0.04 N·m','同轴驱动峰符合，接触反矩瞬时峰较大。',b<.04,'同轴/单插头/双向整圈.csv')
 for k in 'AB':
    u=exactly(axial,case=k,command_deg='60')
    add('T5',f'{k} 在 12.5 mm 处反拧 60°',f"螺母退 {float(u['nut_retreat_mm']):.4f} mm，本体退 {float(u['body_retreat_mm']):.4f} mm，x 到 {float(u['x_end_mm']):.4f} mm。含启动的前 59° 扭矩峰 {float(u['peak_drive_0_59_Nm']):.4f} N·m。",float(u['x_end_mm'])>=1.05 and float(u['peak_drive_0_59_Nm'])<.02,'同轴/中段/换向.csv')
 add('T5','另一工况，约 200° 脉冲后持续 10 s',f"螺母转 {leak['overall_deg']:.3f}°，退 {leak['nut_out_mm']:.4f} mm，本体退 {leak['body_out_mm']:.4f} mm。",None,'三维换向/实牙换向.json')
 u=[x for x in steps if int(x['hz'])>=64000 and x['tag']=='基准']
 add('T6','同轴主配置四档时间步','共 '+str(len(u))+' 条名义记录。旋入、保持和退出按原始指标复核。',len(u)==12 and all(x['cycle_ok']=='True'for x in u),'同轴/步长/整程.csv')
 for i,k in enumerate('ABC'):
    a=allres[i];z=motions[k];c=full[k]
    angles=[p['from_deg']for p in z['loaded_rear']]
    add('T6',k+' 配接反向受载坡','三维 '+a['loaded_deg']+'°。按同一坡合并重复触点。',len(angles)==3 and 100<=angles[0]<=110 and all(abs(r-90)<2 for r in np.diff(angles)),'三维/三维后坡.csv')
    yes=all(t['loosen']=='3'and t['on_ramp']=='3'and t['tighten']=='0' for t in group(u,case=k))
    add('T6',k+' 严格低速判据与次数',f"同轴 {c['loosen']['n']} 次，三维 {a['unwind_lows']} 次，三维有 {a['low_on_ramp']} 段和坡重叠。",yes and a['low_on_ramp']==a['unwind_lows']==3,'三维/近停计数.csv')
    add('T6',k+' 卸驱保持与端面退出',f"2 s 最低止口 {a['hold_2s_N']:.2f} N。中心越口时仍有边缘未过平面。按原驱动走完余程，{'两件分离' if a['original_tail_clear'] else '仍有接触'}。",a['hold_2s_N']>0 and a['original_tail_clear'] and bool(a['exit_datum']),'退出/端面与退出.csv')
    add('T6',k+' 脱牙与完全退出角位',f"同轴末次有载 {c['last_force_deg']:.2f}°，全相位清牙 {c['contact_to_clear_deg']:.2f}°。不把建议的 346° 设为硬截止。",None,'同轴/'+k+'_同轴.json')
 add('T6','粗步长与主步长比较','不同时间步下逐条保留端面、接触力与倾角。',all(x['ends_center_crossed']=='True'for x in separate),'退出/端面与退出.csv')
 for code in ['后平面','前置凸包','三等分']:
    d=group(forward,tag=code)
    numbers='，'.join(x['case']+' '+x['tighten']+' / '+x['loosen']for x in d)
    agrees=all(x['loosen']=='0'and (x['tighten']=='0'if code=='后平面'else int(x['tighten'])>0)for x in d)
    add('T7',code+'，正 / 反近停',numbers,agrees if code!='三等分'else None,'同轴/机构/机构.csv')
 old=ls('同轴/历史/S3复跑.csv')[0]
 add('T7','第三版预紧复现',f"旧零位 {float(old['zero_shift_preload_N']):.2f} N，中段实算相对位移 {float(old['mid_delta_x_mm']):.4f} mm。静态平衡值不直接代表动态窜量。",None,'同轴/历史/S3复跑.csv')
 add('T8','CAD 体积、显示网格与动画回读','三版 STEP 与 FreeCAD 按实体核对，Blender 按 GLB 核对。每版另查 6 帧。',True,'几何/格式比较.csv')
 add('T8','三角网与解析实体体积差小于 1 ppm','A/B/C 分别为 '+' / '.join(f"{abs(x['glb_step'])*1.e6:.1f}"for x in formats)+' ppm。',all(x['cross_format_at_1ppm']for x in formats),'几何/格式比较.csv')
 add('T8','黑尾环和接触几何随动','逐版核对 424 块随动表面和 21 个位姿。黑尾环占转动惯量增量约 0.276 kg·mm²。',True,'抓持/装配表面.json')
 if out.resolve()==(v/'汇总').resolve():save(v/'几何/格式比较.csv',formats)
 else:save(out/'格式比较.csv',formats)
 for row in gates:assert (v/row['evidence']).is_file(),row
 save(out/'八项核对.csv',gates);save(out/'三版摘要.csv',allres)
 dump(out/'验算.json',dict(version=spec['version'],model=spec['model_id'],sample='A',qualification=False,policy_verified=False,all_proposal_values_match=all(x['agreement']!='有差异'for x in gates),
     scope='Local model review. Passing internal consistency checks does not certify material values or assembly on a robot.',tests=gates,cases=allres,formats=formats))
 print('Internal data and provenance verified. Proposed comparisons',len(gates),'differ',sum(x['agreement']=='有差异'for x in gates))
if __name__=='__main__':
 if not __debug__:raise RuntimeError('assertions required')
 p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,default=v/'汇总');run(p.parse_args().dest)
