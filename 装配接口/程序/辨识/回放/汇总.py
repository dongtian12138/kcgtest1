"""Aggregate one row per registered launch and link only its verified viewer packet."""
from pathlib import Path
from collections import Counter
import json,os,sys,math,csv,hashlib,statistics,argparse
import numpy as np
from 硬件 import read,sha
from 读诊断 import diagnostics
base=Path(__file__).resolve().parents[3]
def write(path,b):
    temp=path.with_suffix('.partial')
    temp.write_text(b)
    if path.exists()and path.read_bytes()==temp.read_bytes():temp.unlink()
    else:temp.replace(path)
def csvfile(dest,rows):
    assert rows
    with dest.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def options(project):
    out={}
    with (project/'结果/逐次核验摘要.csv').open(encoding='utf-8-sig')as fp:
        for row in list(csv.reader(fp))[1:]:
            n,l,q,k=row[:4]
            if n in out:assert [out[n][s]for s in ('env','precision','input')]==[l,q,k]
            else:out[n]=dict(number=n,env=l,precision=q,input=k)
    assert len(out)==32
    return dict(sorted(out.items()))
def assemble(project,proof,archive,viewer=None,strict=False):
    cat=options(project);status=read(proof/'环境比对.json')if (proof/'环境比对.json').exists()else None
    cases={};meter=[];forces=[];items=[];extras=[];angles=[]
    for f in sorted((proof/'整程').glob('*.json')):
        d=read(f);tag=d['name'];m=d['variant'];t=d['code'];p=cat[t];tape=archive/tag
        assert f.stem==tag==m+'_L'+t
        assert [p[k]for k in ('env','precision','input')]==[d[k]for k in ('lab','level','case')]
        if status:
            v=status['models'][m]
            assert d['model']==v['model_sha']and d['controller']==v['original_control']
            assert d['mission']==v['original_sequence']and d['evaluator']==v['original_score']
        for k,h in d['records'].items():assert sha(proof/k/f.name)==h
        assert sha(tape/'result.json')==d['receipt']['trial_result']and sha(tape/'姿态.npz')==d['animation_input']
        assert sha(tape/'校验清单.json')==d['retained']
        assert d['paired_control']and all(d['receipt'][k]for k in ('matching_settings','matching_harness','matching_scene'))
        assert d['wire']['nodes']==33 and d['wire']['cores']==32
        assert bool(d['orbit'])==(p['env']=='轨道')
        display=proof/'导帧'/f.name
        if viewer:
            if not display.exists():
                if strict:raise FileNotFoundError(display)
                continue
            assert sha(viewer/'回放数据'/(tag+'.js'))==read(display)['payload']
        if proof.name=='L定版':
            pending=[k for k in ('腕座净空','腕座视场','手臂安装','显示回读','全程止推')if not(proof/k/f.name).is_file()]
            if d['hold']and not (proof/'末态力平衡'/f.name).is_file():pending.append('末态力平衡')
            if pending:
                if strict:raise FileNotFoundError((tag,pending))
                continue
        u=read(tape/'result.json');log=read(tape/'start/start.json')['log']if(tape/'start/start.json').exists()else{}
        shots=read(tape/'pickup/prefix.json')['observations']
        gauge=read(proof/'寻键'/f.name)if (proof/'寻键'/f.name).exists()else None
        previous=project/'辨识/运行'/p['env']/p['precision']/p['input']
        old=read(previous/'result.json')
        assert sha(previous/'result.json')==d['receipt']['original_result']and old['outcome']==d['original_grade']
        assert u['outcome']==d['grade']
        fc=d['force_check']or {};held=d['hold']or {};tok=d['forces'];physical=fc.get('thread',{})
        assert d['passed']==(d['grade']=='SEATED_AND_LOADED')
        peak=[tok[k]for k in ('峰N','窗口峰1msN','窗口峰10msN','窗口峰100msN')]
        assert np.all(np.isfinite(peak))and min(tok['峰N'])>=0.
        assert np.max(np.diff(peak,axis=0))<1.e-6
        # A failed authorization is reported as such even if fingers have opened.
        check=d['checks'] or {}
        reason=d['reason']or ('，'.join(k for k,a in check.items()if not a)or'')
        hold=fc.get('fully_supported')
        if d['passed']:assert d['released']and fc.get('original_contact_window',hold)and fc['hold_steps']==23040
        independent=read(proof/'分离'/f.name)
        wd=d['wire']
        desc=dict(tag=tag,model=m,**p,pass_all=d['passed'],outcome=d['grade'],reason=reason,
            start=bool(d['lift']),entry=d['key_status'],maxdepth=log.get('max_depth'),entry_t=log.get('elapsed_s'),turns=d['turns'],
            seat=fc.get('shoulder_observed'),withdraw=d['released'],sustain=hold,retained=fc.get('minimum_pairs'),
            finaldepth=u.get('final_depth_mm'),stop=fc.get('stop_min_N'),thread=fc.get('thread_min_N'),
            force=peak,normal=d['normal_N'],phase=d['peak']['阶段'],t=d['peak']['秒'],digit=d['peak']['手指'],
            joint=bool(fc.get('thread')),meshdepth=physical.get('maximum_intersection_um'),
            clearance=d['spatial_upper_mm'],peak_s=d['forces']['任一超30秒'],FCL=independent.get('FCL_tested',0),
            mismatch=independent.get('FCL_disagreements',0),pressure_error=fc.get('worst_equation_error_N'),open_steps=fc.get('gap_pressure_steps'),
            handwire=d['hand_cable']['交叠记录数'],time=d['elapsed'],steps=d['steps'],
            cableN=wd['force_peak_N'],cableNm=wd['moment_peak_Nm'],wire_extent=[wd['min_length_mm'],wd['max_length_mm']],wire_root_error=wd['max_root_error_mm'],wire_frames=wd['frames'],
            gate=(gauge['gauge']['clear']if gauge and gauge['gauge']else None),
            first_thread=fc.get('first_thread_depth_mm'),peak_depth=(fc.get('depth_extrema_mm')or[None,None])[1],label='J599'if m!='TE'else'TE D38999',original=d['original_grade'],
            modelsha=d['model'],result=d['receipt']['trial_result'],warnings=d['warnings'],outside=d['outside_tables'])
        meta=diagnostics(proof,d,tape,strict);desc.update(meta)
        line_wire=read(proof/'腕座净空'/f.name).get('wire')if proof.name=='L定版'else None
        if line_wire:
            assert line_wire['source']==wd['wire_record']
            assert abs(line_wire['sample_N']-wd['force_peak_N'])<1.e-9
            assert abs(line_wire['sample_Nm']-wd['moment_peak_Nm'])<1.e-9
        desc['root_steps']=line_wire
        ending=proof/'末态力平衡'/f.name
        if ending.exists():
            x=read(ending)
            assert x['source']==d['model']and x['result']==desc['result']and x['trial']==d['receipt']['trial_manifest']
            desc['equilibrium']=dict(gap=x['min_rim_gap_mm'],annulus=x['min_annulus_gap_mm'],D=x['terminal_depth'],
                arm_on=x['hand_on_connector'],flange_on=x['hand_on_flange'],reactions={k:v[2]for k,v in x['wrench_at_lip'].items()},
                wrench=x['static_whole_residual'],residual=x['dynamic_residual'],sha=sha(ending))
        pressure=proof/'全程止推'/f.name
        if pressure.is_file():
            audit=read(pressure)
            assert audit['model']==d['model']and audit['source']==desc['result']
            assert audit['records']==d['steps']and not audit['rescored']
            desc['bearing']=dict(clear=audit['clear_gap_steps'],peak=audit['pressure_high_N'],steps=audit['records'],
                 loaded_mechanical=fc.get('mechanical_window_only'))
        for i,v in enumerate(meta['instant']):
            if not v:continue
            extras.append(dict(配置=m,编号=t,环境=p['env'],精度=p['precision'],来料=p['input'],手指='F'+str(i+1),
                单指瞬时峰N=peak[0][i],时刻秒=v['s'],阶段=v['stage'],阶段内步号=v['step'],
                峰值时潜在接触部位='、'.join(v['parts']),候选接触对数=v['contacts']))
        for point in meta['angles']:
            angles.append(dict(配置=m,编号=t,环境=p['env'],精度=p['precision'],来料=p['input'],动作=point['action'],
                承载峰时刻秒=point['s'],本段套筒净转角度=point['spin'],本段本体增量mm=point['feed'],
                螺纹法向和峰N=point['N'],同刻轴线倾角度=point['tilt'],同刻螺套原点偏心mm=point['offset'],
                同刻承载对数=point['pairs'],同刻角相位度=point['reg'],扫描步长度=point['step_deg'],
                原位开口样本数=point['counts'][0],只归中开口样本数=point['counts'][1],只校正倾角开口样本数=point['counts'][2],
                同轴开口样本数=point['counts'][3],原位无交叠宽度=point['widths'][0],只归中无交叠宽度=point['widths'][1],
                只校正倾角无交叠宽度=point['widths'][2],同轴无交叠宽度=point['widths'][3],粗网格原位宽度=point['delta'][0]))
        assert tag not in cases;cases[tag]=desc
        line={'配置':m,'编号':t,'环境':p['env'],'精度':p['precision'],'来料':p['input'],'原判':desc['outcome'],'终止或未通过项':reason,
              '试提确认':d['lift'],'寻键停止依据':desc['entry'],'寻键最深mm':desc['maxdepth'],'螺纹首承载深度mm':desc['first_thread'],
              '进入旋进':d['entered_rotation'],'旋转段数':d['turns'],'曾抵肩':desc['seat'],'已撤手':desc['withdraw'],
              '保持窗最低止口N':desc['stop'],'保持窗最低牙面N':desc['thread'],'保持窗最低承载对数':desc['retained'],'整程通过':d['passed'],
              '运行秒':desc['time'],'记录步数':d['steps'],'合力峰所在动作':desc['phase'],'合力峰手指':desc['digit'],'原M2同条件':d['original_grade'],
              '模型SHA256':d['model'],'结果SHA256':desc['result']}
        balanced=desc.get('equilibrium',{})
        line.update(末帧本体插深mm=balanced.get('D'),末帧金属止口间隙mm=balanced.get('gap'),末帧周边密封间隙mm=balanced.get('annulus'))
        x=meta['observer']or{};z=meta['extension']or{}
        line.update(复核控制拍数=x.get('ticks'),报警数=x.get('alarms'),重置数=x.get('clears'),批准数=x.get('permits'),
                    另验延长控制正常=z.get('control_ok'),另验延长正报警=z.get('alerts'),另验延长复位=z.get('resets'),
                    另验60秒承载且控制正常=z.get('combined'),另验60秒持续承载=z.get('full'),另验一分钟失效步=z.get('unloaded'),另验一分钟止口最低N=z.get('low_stop'),
                    另验一分钟牙面最低N=z.get('low_thread'),输入SHA256=d['receipt']['current_input'],原始记录SHA256=d['receipt']['trial_manifest'])
        q=meta['seal']or{}
        line.update(交接后最深mm=desc['peak_depth'],最深时承载对数=q.get('pin_at_depth'),
                    红带轴向最小覆盖量峰值mm=q.get('edge'),红带越过且止口无载步数=q.get('unloaded_steps'),
                    周边密封最小几何间隙下界mm=q.get('clearance'),密封总法向和峰N=q.get('peak'),
                    仅孔周密封承载步数=q.get('lip_steps'),仅孔周密封承载阶段峰N=q.get('max_lip_only'),
                    同刻孔周参考和N=q.get('lip_ref'),同刻周边参考和N=q.get('outer_ref'))
        release=meta['release']or{};approved=release.get('actual')or{}
        line.update(撤手许可数=release.get('accepts'),许可后未抵肩=release.get('missed'),螺套净转角度=release.get('rotation_deg'),
                    末次许可动作=approved.get('turn'),许可时止口反力N=(approved.get('post_hoc')or{}).get('shoulder_at_vote_N'))
        items.append(line)
        forces.append(dict(list(line.items())[:5],**{('F'+str(j+1)+'_'+k+'_N'):peak[i][j]
             for i,k in enumerate(['瞬时','1ms','10ms','100ms'])for j in range(3)},
             **{f'F{j+1}_法向和_N':d['normal_N'][j]for j in range(3)},超30N累计秒=desc['peak_s'],峰值动作=desc['phase'],
             计入法兰峰值N=max(d['including_flange']['峰N'])if d.get('including_flange')else None))
        wire_self=meta.get('self_distance')or{}
        b=desc.get('bearing')or{}
        line.update(止推核验步数=b.get('steps'),止推法向力误差峰N=b.get('peak'),止推开隙带压步数=b.get('clear'),机械保持另查=b.get('loaded_mechanical'))
        meter.append(dict(list(line.items())[:5],载荷非零指帧=d['load_frames'],表面距离下界mm=d['spatial_lower_mm'],
             表面距离上界mm=d['spatial_upper_mm'],工作牙最深交叠微米=desc['meshdepth'],局部复查数=desc['FCL'],
             符号不符数=desc['mismatch'],正间隙承力步数=desc['open_steps'],压力方程最大差N=desc['pressure_error'],
             线束样本=wd['frames'],手线交叠记录=d['hand_cable']['交叠记录数'],出线点最大差mm=wd['max_root_error_mm'],线束根部240Hz峰力N=wd['force_peak_N'],线束根部240Hz峰矩Nm=wd['moment_peak_Nm'],
             线束根部逐步峰力N=(line_wire or{}).get('step_N'),线束根部逐步峰矩Nm=(line_wire or{}).get('step_Nm'),
             线束逐步覆盖到末态=(line_wire or{}).get('complete'),
             最短mm=wd['min_length_mm'],最长mm=wd['max_length_mm'],求解警告=d['warnings'],载荷越表=d['outside_tables'],
             线束原综合余量下界mm=wire_self.get('original'),仅非相邻段含出线扩径间隙下界mm=wire_self.get('bound'),
             线段配对检查数=wire_self.get('checks'),自距未排除接触的时段数=wire_self.get('uncertain')))
    counts={}
    for v in ('C','TE','A','B'):
        lot=[row for row in cases.values()if row['model']==v]
        if strict and v in ('C','TE'):assert sorted(r['number']for r in lot)==list(cat)
        counts[v]=dict(completed=len(lot),passed=sum(c['pass_all']for c in lot),outcomes=dict(Counter(r['outcome']for r in lot)))
        if lot:
            counts[v].update(worst_N=np.max(np.array([r['force']for r in lot]),axis=(0,2)).tolist(),
                both_30=[sum(r['pass_all']and max(r['force'][i])<=30 for r in lot)for i in range(4)],
                below30=[sum(max(r['force'][i])<=30 for r in lot)for i in range(4)])
    states={'bearing'in c for c in cases.values()}
    assert len(states)==1,'Different bearing formulations require separate reports'
    report=dict(corrected_bearing=states.pop(),labels=cat,data=cases,totals=counts,source=sha(project/'辨识/登记.json'),script=sha(Path(__file__)),diagnostics=sha(Path(__file__).with_name('读诊断.py')),paired=bool(status))
    if cases:
        if angles:csvfile(proof/'逐次起牙相位.csv',angles)
        if extras:csvfile(proof/'逐指峰值部位.csv',extras)
        for n,rows in [('整程',items),('指力',forces),('接触和线束',meter)]:csvfile(proof/('逐例'+n+'.csv'),rows)
        write(proof/'统计.json',json.dumps(report,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    return report
def page(report,file,linked):
    html=(Path(__file__).with_name('对照.in')).read_text()
    d=dict(report,linked=linked)
    text=json.dumps(d,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/')
    write(file,html.replace('/*DATA*/{}',text))
if __name__=='__main__':
    if not __debug__:raise SystemExit('enable checks')
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('project','evidence','archive'):p.add_argument(k,type=Path)
    p.add_argument('--viewer',type=Path);p.add_argument('--strict',action='store_true');p.add_argument('--standalone',type=Path)
    a=p.parse_args();r=assemble(a.project,a.evidence,a.archive,a.viewer,a.strict)
    print({k:(v['passed'],v['completed'])for k,v in r['totals'].items()})
    if a.viewer:page(r,a.viewer/'装配对照.html',True)
    if a.standalone:page(r,a.standalone,False)
