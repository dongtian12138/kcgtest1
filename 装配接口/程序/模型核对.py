"""Aggregate frozen independent contact checks. No configuration is accepted on appearance.
Timestamp, fixture, and robot trials have different scopes and are kept separate.
"""
from pathlib import Path
import csv,hashlib,json,math,sys,argparse,itertools,statistics
home=Path(__file__).resolve().parents[1];src=home.parent;V=home/'验证'
def read(p):return json.loads(p.read_text())
def sha(f):
    with f.open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def require(ok,context):
    if not ok:raise ValueError(str(context))
def rows(p):
    with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def tab(p,x):
    if not x:raise ValueError(p)
    with p.open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(x[0]),lineterminator='\n');w.writeheader();w.writerows(x)
def write(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def per_load(version='平衡'):
    cases=[]
    for k,sgn,F in itertools.product(['C','TE'],[-1,1],[20,90,240]):
        name=f'{k}_7680_{sgn}_{F}.json'
        pre,post=[read(V/directory/'传力'/name)for directory in ('跨界',version)]
        if version in ('导向','平衡'):
            require(post['source_sha']==read(V/version/'独立环境/构建比对.json')[k]['provenance'],name)
        for r in (pre,post):
            require(not r['error'] and not r['warnings']and r['solved']==r['expected'],name)
            require((r['case'],r['load_N'],r['sign'],r['hz'])==(k,F,sgn,7680),name)
            require(r['friction_work_J']<0. and r['minimum_forward_rate']>0.,name)
        cases.append(dict(case=k,sign=sgn,load_N=F,mean_axial_N=post['axial_mean_N'],
            lead_mm_rev=post['effective_lead_mm'],reference_Nm=post['reference_effort_Nm'],
            prediction_Nm=post['observed_effort_Nm'],relative_error=post['relative_moment_error'],
            open_load_fraction_before=pre['mean_pressure_at_projected_open_fraction'],
            open_load_fraction_after=post['mean_pressure_at_projected_open_fraction'],
            max_open_before_um=pre['max_gap_with_force_um'],max_open_after_um=post['max_gap_with_force_um'],
            L1_correction_ratio_before=pre['mean_cone_adjustment'],L1_correction_ratio_after=post['mean_cone_adjustment'],
            net_friction_work_J=post['friction_work_J'],positive_work_J=post['positive_friction_J'],
            cone_excess_N=post['cone_excess_N'],max_interference_um=post['peak_overlap_um'],max_last_delta_N=post['max_last_update_N'],
            pre_sha=pre['raw_sha'],post_sha=post['raw_sha']))
    return cases
def geometry():
    a=[]
    for model in ['C','TE']:
        for step in [.25,.5,1.]:
            doc=read(V/'跨界/导程回读'/f"{model}_{str(step).replace('.','p')}.json")
            require(doc['samples']==960 and doc['traction_direction_errors']==0,doc)
            require(doc['interior_count']+doc['end_count']==doc['active_samples'],doc)
            virtual=read(V/'跨界/牙端'/(model+'.json'))
            require(virtual['independent_FCL_agreement']and virtual['comparisons']==576 and virtual['poses']==288,virtual)
            a.append(dict(model=model,mesh_step_deg=step,positions=doc['samples'],loaded=doc['active_samples'],
                regular=doc['interior_count'],ends=doc['end_count'],no_material=doc['free_starts'],wrong_sign=doc['traction_direction_errors'],
                reference_dry_arm_mm=doc['lead_per_rad_mm'],dry_err95_mm=doc['dry_interior_error_mm'][2],
                dry_errmax_mm=doc['dry_interior_error_mm'][3],sliding_arm_mm=doc['with_friction_mm'],
                sliding_errmax_mm=doc['sliding_interior_error_mm'][3],sliding_relative_limit=doc['sliding_interior_error_mm'][3]/doc['with_friction_mm'],
                raw_dry_incl_ends_max_mm=doc['dry_error_mm'][3],raw_sliding_incl_ends_max_mm=doc['sliding_error_mm'][3],
                FCL_poses_all_meshes=virtual['poses'],max_dUdx_error_N=virtual['max_force_error_N'],
                max_dUdtheta_error_Nmm=virtual['max_moment_error_Nmm'],surface=doc['mesh_sha']))
    # The mating interface is shared. The two invocations are not two independent physical units.
    require([r['surface']for r in a[:3]]==[r['surface']for r in a[3:]],'BB-DD surface mismatch')
    return a
def boundaries():
    pairs=[]
    for m,phase in itertools.product(['C','TE'],['0','7p5','15','22p5']):
        before,after=[read(V/'跨界/边界旋转'/f'{m}_{name}_free_{phase}_7680.json')for name in ['sector','incident']]
        for key in ('command_sha','mesh','hz','phase_deg','law','evaluation_deg','model','steps'):require(before[key]==after[key],key)
        def angles(x):return ' '.join(f"{e['start_deg']:.4f}"for e in x['events']if e['within'])
        pairs.append(dict(model=m,phase_deg=before['phase_deg'],window_start_deg=after['evaluation_deg'][0],window_end_deg=after['evaluation_deg'][1],
            before_n=before['dwell_count'],after_n=after['dwell_count'],before_angles=angles(before),after_angles=angles(after),
            before_bisector_steps=before['fallback_steps'],after_bisector_steps=after['fallback_steps'],
            peak_before_N=before['peak_in_motion_N'],peak_after_N=after['peak_in_motion_N'],command_sha=before['command_sha'],
            original=before['raw_sha'],corrected=after['raw_sha']))
    return pairs
def cycles(folder,keys,frequencies,require_all=True):
    rows=[]
    for k,hz in itertools.product(keys,frequencies):
        p=folder/(k+'_free_'+str(hz)+'.json')
        if not p.exists() and not require_all:continue
        d=read(p);metrics=d.get('metal_sliding',{})
        require(d['hz']==hz and d['model']==k and d['dimensions']==8,p)
        require(p.with_suffix('.csv').is_file(),p)
        reference=read(src/'J599-S3/验证/旋松/resolution/A_S3_512000.json')
        require(d['input_sha256']==reference['input_sha256'],p)
        t=d.get('tighten',{});b=d.get('loosen',{})
        if d.get('cycle_ok'):
            require(d['hold_abs_Nm']==0. and d['hold_min_shoulder_N']>0. and d['hold_pairs']==(128 if k in ('TE','C')else 0),p)
            require(not d['alerts'] and not d['error'] and d['end_clear'],p)
        picked=[e for e in b.get('events',[])if e['kind']=='行程中']
        for section in (b,t):
            if 'on_stop'in section:require(section['n']==section['on_stop']+section['in_travel'],p)
        rows.append(dict(model=k,hz=hz,complete=d['cycle_ok'],error=d['error'],steps=d['steps'],
            first_stop_time_s=d.get('first_shoulder_s'),hold_min_shoulder_N=d.get('hold_min_shoulder_N'),pairs=d.get('hold_pairs'),
            close_low_speed_bouts=t.get('n'),on_loaded_stop=t.get('on_stop'),closing_in_travel=t.get('in_travel'),
            opening_in_travel=b.get('in_travel'),opening_bouts=b.get('n'),
            opening_position_deg=' '.join('%.5f'%e['deg']for e in picked),dwell_ms=' '.join('%.4f'%e['duration_ms']for e in picked),
            thread_clear_deg=d.get('contact_to_clear_deg'),body_clear_deg=b.get('travel_deg'),max_overlap_um=d.get('interference_um'),
            above_short_lookup=bool(d.get('interference_um',0)>20.),peak_thread_sum_N=d.get('peak_thread_sum_N'),thread_5ms_N=d.get('max_thread_average_5ms_N'),largest_solver_error_N=metrics.get('peak_pressure_residual_N'),
            relative_metal_error=metrics.get('L1_relative_error'),peak_open_load_N=metrics.get('max_pressure_across_gap_N'),
            clearance_with_load_um=metrics.get('largest_gap_um'),positive_friction_work_J=metrics.get('positive_friction_J'),
            friction_work_J=metrics.get('friction_work_J'),cone_excess_N=metrics.get('cone_excess_N'),
            measured_duration_s=d['stop_time'],solver_steps=metrics.get('peak_solver_steps'),last_correction_N=metrics.get('last_delta_max_N'),
            record=d['record_sha'],clock=d['input_sha256']))
    return rows
def produce(dest,complete=False,version='平衡'):
    x=per_load(version);p=boundaries();g=geometry()
    if complete:c=cycles(V/version/'装配台架',['A','B','C','TE'],[7680,15360,30720])
    else:c=[]
    desk=read(src/'J599-S3/验证/样件审核.json')
    require(desk['conditions']==225,'handheld')
    slow=rows(V/'三次/双向慢转/同轴8秒.csv')
    require(len(slow)==12,'torque fixture')
    require(all(float(t['thread_to_first_red_s'])>=5 and float(t['unwind_to_last_thread_s'])>=5 for t in slow),'time')
    data=dict(photo_fit='S3.0',observer='direction and three catches per approximate turn, no torque measurement',operator_series=desk['experiment'],
      prior_overlaps=dict(sets=len(p),interior_stall_before=sum(u['before_n']>0 for u in p),interior_stall_after=sum(u['after_n']>0 for u in p),
        residual_alternate_steps=sum(u['after_bisector_steps']for u in p)),
      torque=dict(tests=len(x),max_error_relative=max(t['relative_error']for t in x),max_open_after_um=max(t['max_open_after_um']for t in x),
                  max_open_before_um=max(t['max_open_before_um']for t in x),peak_positive_work_J=max(t['positive_work_J']for t in x),
                  min_lead_mm_rev=min(t['lead_mm_rev']for t in x),max_lead_mm_rev=max(t['lead_mm_rev']for t in x)),
      static_work_paired=g,whole_cycle=c)
    dest.mkdir(parents=True,exist_ok=True)
    for name,items in [('力矩与进给',x),('分区转动',p),('牙面虚功',g)]:tab(dest/(name+'.csv'),items)
    if c:tab(dest/'三维整程.csv',c)
    write(dest/('总核查.json'if complete else'台架基础核查.json'),data)
    print(len(x),'dynamometer cases,',len(p),'boundary pairs,',len(g),'mesh sweeps,',len(c),'complete-cycle records')
    return data
if __name__=='__main__':
    pa=argparse.ArgumentParser(description=__doc__);pa.add_argument('--full',action='store_true')
    pa.add_argument('--out',type=Path)
    pa.add_argument('--version',choices=['导向','平衡'],default='平衡')
    a=pa.parse_args();produce(a.out or V/a.version/'核验',a.full,a.version)
