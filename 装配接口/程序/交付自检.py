"""Validate the public L dossier, model evidence and full archive without hardware. No re-scoring."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import zipfile,argparse,base64,csv,gzip,json,math,os,re,struct,subprocess as sp,sys
if not __debug__:raise SystemExit('run without -O: verification uses assertions')
ad=Path(__file__).resolve().parents[1];root=ad.parent
V=ad/'验证';W=V/'压力';D=V/'导向';G=V/'平衡'
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    h=sha256()
    with p.open('rb')as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()
def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def close(a,b,tol=1.e-6):
    if not (math.isfinite(a)and math.isfinite(b) and abs(a-b)<=tol):raise ValueError((a,b,tol))
def files():
    m=root/'SHA256SUMS.txt'
    if m.exists():
        seen=set()
        for line in m.read_text(encoding='utf-8').splitlines():
            h,k=line.split('  ',1);p=(root/k).resolve()
            assert p.is_relative_to(root)and p.is_file()and p not in seen,k
            assert sha(p)==h,k
            seen.add(p)
        assert ad/'模型/双槽22D.npz'in seen and root/'打开模型.html'in seen and root/'SOURCE.txt'in seen
        print('SHA256',len(seen),'files')
    assert len(csvrows(V/'原件索引.csv'))==12
    cl=load(V/'双槽表.json')
    assert cl['sha256']==sha(ad/'模型/双槽22D.npz')and cl['points']==177008
    assert cl['contact']['count']==128 and cl['contact']['size']=='22D'
    assert len((root/'J599-R2/J599_模型说明与验证.pdf').read_bytes())>100000
    ref=load(root/'TE-D38999-J35-M3/验证/几何/原厂抓持对比.json')
    assert len(ref['records'])==ref['samples']==234
    close(max(abs(r[-1])for r in ref['records']),ref['max_radius_error_mm'],1.e-8)
    assert ref['max_radius_error_mm']<.001
    img=V/'实物';u=load(img/'侧照留组.json');guide=load(img/'外轮廓.json')
    assert u['model']==guide['model_sha']==sha(root/'J599-S3/模型/spec.json')
    assert guide['surface_sha']==sha(root/'J599-S3/模型/表面/J599_contact.npz')
    assert u['landmarks']==sha(root/'J599-R2/程序/侧照标定.py')
    scans=csvrows(img/'投影直径.csv');err=csvrows(img/'侧照留组.csv')
    assert len(scans)==372 and len(err)==148 and len(csvrows(img/'槽位复核.csv'))==12
    from statistics import median
    for n in ('2','3'):
        y=guide['records'][n]
        assert len([e for e in err if e['photo']==n])==u['results'][n]['test_samples']==74
        m=[r for r in scans if r['image']==n and float(r['smoothing_px'])==2.]
        lookup={(int(z['side']),int(z['x_px'])):z for z in m};assert len(lookup)==62
        cols=sorted(set(k[1]for k in lookup));assert len(cols)==31
        def width(x,j):return float(lookup[1,x][j])-float(lookup[0,x][j])
        for label in y['width_test']:
            seen=median([100*(width(x,'CAD_px')/width(x,label)-1.)for x in cols])
            close(seen,y['width_test'][label]['median_ratio_error_pct'])
    ver=load(D/'核验/构建版本.json')
    for k in ('A','B','C','TE'):
        gate=load(D/'间隙'/('导向_'+k+'_24.json'))
        assert len(gate['holes'])==4 and all(r['free']for r in gate['holes'])
        assert len(gate['poses'])==13 and all(r['ok']for r in gate['poses'])
        gauge=load(D/'定姿'/(k+'_envelope4.json'))
        mesh=load(G/'独立环境'/(k+'_空间检具.json'))
        table=load(G/'编号'/(k+'.json'));src=ver['models'][k]['source']
        assert gauge['frames']==20 and not gauge['new_disagreements']and gauge['sha']==src['data/grasp.xml']
        assert gauge['geometry']['source']==sha(ad/'程序/导向包络.py')
        assert mesh['sha256_table']==src['physics/mate_tables.hpp'] and mesh['max_wet']==(0 if k in 'AB'else 128)
        assert not any(mesh['extrapolation_counts'])and mesh['max_group_loss_N']<1.e-8 and mesh['max_group_couple_error_Nmm']<1.e-8
        stats=mesh['mesh']
        assert stats['samples']==530 and stats['crossed']==265
        assert not any(stats[t]for t in ('mismatched','orphan','uncovered'))
        assert table['geometry']==gate['colliders']==table['digit_slots']==table['record_slots']
        assert table['key_count']==5 and table['finger_pieces']==96 and table['wall_cells']==930
        assert table['last_key']<table['geometry'] and table['last_finger']<table['geometry']
        assert table['return_code']==0 and table['model_sha']==load(G/'独立环境/构建比对.json')[k]['provenance']
        if k in ('C','TE'):
            probe=load(G/'起牙'/(k+'_接续.json'))
            assert probe['provenance']==table['model_sha']and probe['N']==10716
            assert probe['reindexed']==probe['cleared']==76 and probe['unresolved']==0
            assert probe['maximum_cold_warm_difference']<1.e-9
    print('Gages: 2 side views, 234 radial comparisons, 4 builds, 2 shared thread surfaces')
    sat=load(V/'三维旋转/分离证据.json')
    assert sat['random_total']==sat['strict_separations']+sat['intersections']==800
    assert sat['wrong_clearances']==0 and all(r['exact']['separation_mm']>0 for r in sat['records'])
def static():
    j=load(D/'静置/切向静置.json');t=load(D/'静置/TE_静摩擦.json')
    for x in [j,t]:
        assert x.get('steps',x.get('reg_samples'))==1920*600 and not x['warnings']
        assert x['change_last_half_deg']<1.e-6
        assert x.get('restored_state_identical',x.get('checkpoint_reproduced')) and x['checkpoint_samples']>0
    assert abs(j['equilibrium_error_Nmm'])<1.e-6
    data=load(D/'静置/双侧_切向弹性齿谷.json')['rows']
    assert len(data)==25
    q=load(D/'静置/双侧_切向弹性齿谷.json')
    close(q['angle_pitch_rad'],math.tau/3)
    assert q['coupling_sha']==j['sha'] and q['provenance_sha']==load(D/'独立环境/构建比对.json')['C']['provenance']
    markers=csvrows(D/'静置/准静态核对.csv')
    assert len(markers)==72 and len(csvrows(D/'静置/转动分辨率.csv'))==72
    for x in data:
        if x['ramp_Nm_s']:
            assert x['ramp_Nm_s']*x['onset_Nm']>0
            # A displacement of 0.001 periods is now 0.12 deg. Compare
            # at that displacement, not to the zero-travel static limit.
            if x['hz']in (1920,7680,30720):
                ref,=[v for v in markers if int(v['hz'])==x['hz']and float(v['ramp_Nm_s'])==x['ramp_Nm_s']and float(v['angle_deg'])>.11]
                close(float(ref['recorded_Nm']),x['onset_Nm'])
                close(float(ref['static_limit_Nm']),x['analytic_Nm'])
                slow,=[v for v in markers if int(v['hz'])==x['hz']and float(v['ramp_Nm_s'])==.03*x['ramp_Nm_s']and float(v['angle_deg'])>.11]
                close(float(slow['reference_at_angle_Nm']),float(ref['reference_at_angle_Nm']))
                assert float(slow['abs_error_angle_Nm'])<.0004
        else:assert x['max_no_drive_rad']<1.e-6
    print('rest and breakaway',2,'x 600 s, 25 J599 valley trials, 18 torque ramps')
def turns():
    doc=load(G/'核验/总核查.json')
    assert doc['photo_fit']=='S3.0'and len(doc['whole_cycle'])==12
    assert doc['torque']['tests']==12 and doc['torque']['max_error_relative']<.006
    assert doc['torque']['max_open_after_um']==0.
    assert doc['prior_overlaps']['interior_stall_before']==8 and doc['prior_overlaps']['interior_stall_after']==0
    assert len(csvrows(G/'核验/台架逐段.csv'))==12
    result={}
    for rec in doc['whole_cycle']:
        k=rec['model'];hz=rec['hz'];case=k+'_'+str(hz)
        assert case not in result and hz in (7680,15360,30720)
        f=G/'装配台架'/(k+'_free_'+str(hz)+'.json')
        v=load(f);raw=csvrows(f.with_suffix('.csv'))
        assert len(raw)>100 and v['record_sha']==rec['record'] and v['dimensions']==8
        assert all(float(q['time_s'])<float(r['time_s'])for q,r in zip(raw,raw[1:]))
        assert v['cycle_ok'] and rec['complete']and not v['alerts']and not v['error']and v['end_clear']
        assert v['hold_abs_Nm']==0. and v['hold_min_shoulder_N']>0 and v['hold_pairs']==(0 if k in 'AB'else 128)
        assert v['interference_um']==rec['max_overlap_um']and v['interference_um']<80.
        t,r=v['tighten'],v['loosen']
        assert t['n']==t['on_stop']+t['in_travel']
        assert t['in_travel']==rec['closing_in_travel'] and r['n']==rec['opening_in_travel']
        vals=[e['deg'] for e in r['events']if e['kind']=='行程中']
        assert len(vals)==r['n']
        assert v['max_pairs']==(0 if k in ('A','B') else 128)
        assert v['source_sha']==load(G/'独立环境/构建比对.json')[k]['provenance']
        assert v['force_balance']['source']==sha(ad/'模型/步末平衡.hpp')
        assert v['metal_sliding']['positive_friction_J']==rec['positive_friction_work_J']
        z=G/'阻力复核'/(f.stem+'.json')
        check=load(z)
        assert check['record_sha']==v['record_sha'] and check['report']==sha(f)
        assert check['tighten']==t['in_travel'] and check['loosen']==r['n']
        assert len(csvrows(z.parent/(f.stem+'_原判敏感性.csv')))==check['limit_sweep']==32
        result[case]=[t['in_travel'],r['n']]
    controls=csvrows(G/'第二处/摩擦与位置.csv')
    assert len(controls)==12 and len({(i['Hz'],i['mu'],i['initial_setback_mm']) for i in controls})==12
    nominal=load(G/'装配台架/A_free_7680.json')
    for variant in ('flat','symmetric','mirror','shift'):
        tr=load(G/'面形对照'/variant/'A_free_7680.json')
        assert tr['counterfactual']['hypothesis']==variant
        assert tr['counterfactual']['from_provenance']==nominal['source_sha']
        assert tr['input_sha256']==nominal['input_sha256']and tr['mesh_sha']==nominal['mesh_sha']
        assert tr['record_sha']!=nominal['record_sha']
    assert len(csvrows(W/'起牙/姿态与网格.csv'))==66
    assert len(load(W/'壳体/方向核查.json')['localized_pairs'])==2
    print('in-travel dwells at the nominal input',result)
    return result
def local():
    f=W/'最小分离'
    q=load(f/'局部核查.json')
    assert q['input']==sha(f/'交界位姿.npz')and q['source']==sha(ad/'模型/局部分离.hpp')
    assert q['rows']==10716 and q['prior_violations']==1 and q['geometric_violations']==0
    assert q['old_jump_um']>q['rigid_step_bound_um']>abs(q['new_jump_um'])
    assert len(csvrows(f/'逐点分离.csv'))==q['FCL_checks']==70
    assert len(csvrows(f/'变位虚功.csv'))==q['work_count']==378
    z=load(f/'起头换位.json')
    assert len(csvrows(f/'起头换位.csv'))==z['verified']==z['N']==960 and z['contacts']+z['disjoint']==960
    r=load(f/'法向投影.json')
    assert r['tests']==13 and r['source']==sha(ad/'模型/力矩投影.hpp')
    assert r['maximum_solved_error']<1.e-8 and r['maximum_power_error']<1.e-8
    assert len(csvrows(W/'壳体/工作牙分布.csv'))==16
    assert len(csvrows(W/'壳体/留出/工作牙分布.csv'))==16
    assert len(csvrows(W/'壳体/两位置拟合.csv'))==6
    for group in (W/'壳体',W/'壳体/留出'):
        assert len(load(group/'工作牙载荷.json')['solves'])==32
        assert len(load(group/'积分收敛.json'))==16
    assert len(csvrows(W/'壳体/留出/预测_fine.csv'))==8
    assert len(csvrows(W/'壳体/单元和支撑.csv'))==24
    for mesh in csvrows(W/'壳体/实体和网格.csv'):
        name='J599-S3'if mesh['model']=='J599'else'TE-D38999-J35-M3'
        assert mesh['step_sha256']==sha(root/name/'模型/CAD/components'/(mesh['part']+'.step'))
        assert float(mesh['min_element_mm3'])>0.
    print('independent checks',z['N'],'orientation tests, 13 wrench tests and 64 working flank solves')

def materials(L,strict):
    folder=L/'材料复核';heights={'软':.6,'标称':1.,'硬':1.4}
    files={e.stem:e for e in folder.glob('*.json')}
    if strict:assert all('TE_L01_'+k+'_88_118'in files for k in heights)
    src=ad/'程序/辨识'
    starts=set()
    for stem,f in files.items():
        x=load(f);k=x['material'];case=x['name']
        r=load(L/'整程'/(case+'.json'))
        assert x['input']==r['receipt']['current_input']and x['model']==r['model']
        assert x['source']==sha(src/'密封分支.py')
        assert x['observed']['guard']==r['controller'] and x['observed']['controller_source']==r['mission']
        assert x['observed']['moduli_MPa']==dict(G_lip=heights[k],G_ring=heights[k])
        assert x['diagnostic'] and not x['grade_assigned']and len(x['checked_prefix'])==8
        assert x['first_loaded_step']-x['first_step']==x['unloaded_reference_steps']==20595
        assert x['start']==88 and x['end_before']==119 and x['last_action']<=118
        assert x['same_prefix']==(x['rows'] if k=='标称'else x['unloaded_reference_steps'])
        assert x['series']==sha(f.with_suffix('.csv'))
        starts.add((x['origin'],x['first_step'],x['request']))
        s=folder/'载荷'/f.name
        if not strict and not s.is_file():continue
        b=load(s)
        assert b['key']==k and b['case']==case and b['branch']==sha(f)
        assert b['program']==sha(src/'材料载荷.py')and b['method']==sha(src.parent/'力峰时间.py')
        assert b['same_start']==x['origin']and b['guard']==r['controller']and not b['rescored']
        assert b['integration_steps']==x['rows'] and b['clock_hz']==x['clock_hz']==7680
        close(b['deepest']['depth_mm'],x['max_depth_mm']);close(b['peak_seal']['seal_N'],x['max_seal_N'])
        assert (b['shoulder_positive_steps']>0)==(x['max_stop_N']>0)
        for j,u in enumerate(b['hand']):
            assert u['finger']==j+1 and [t['ms']for t in u['windows']]==[0,1,10,100]
            close(u['windows'][0]['peak_N'],x['peak_N'][j])
        for j,peak in enumerate(b['peak_envelope_N']):
            close(max(u['windows'][j]['peak_N']for u in b['hand']),peak)
        for a in b['crossings']:
            z=a['target_mm'];hit=a['first_observation']
            if hit is None:assert z>x['max_depth_mm']
            else:assert a['previous_depth_mm']<z<=hit['depth_mm']
    if files:assert len(starts)==1
def study(strict,corrected):
    L=V/('L定版'if corrected else'L整程')
    if not corrected:materials(L,strict)
    m=load(L/'环境比对.json')
    assert m['case_count']==32 and len(m['cases'])==32 and set(m['environments'])=={'地面','轨道'}
    registration=load(L/'独立复建.json')
    assert registration['reference']==sha(L/'环境比对.json')
    scene=load(L/'场景来源.json');coded=load(L/'场景构建.json');cable=load(L/'出线核对.json')
    assert scene['shapes']==21 and scene['discarded']==['core','nut','band','socket']
    assert cable['scene']==sha(L/'场景来源.json') and len(cable['checked'])==4
    assert coded['display_fps']==24 and coded['segments']==32
    for k in ('A','B','C','TE'):
        v=m['models'][k];b=v['model_sha']
        assert v['files']==142 and v['unchanged']==(118 if k=='TE'else 116)
        q=load(L/'编号'/(k+'.json'));assert q['model_sha']==b and q['return_code']==0
        assert q['geometry']==q['digit_slots']==q['record_slots']==(1564 if k=='TE'else 1918)
        assert q['wall_cells']==930 and q['key_count']==5 and q['finger_pieces']==111
        assert registration['models'][k]['source']==b and registration['models'][k]['items']==145
        guard=load(L/'导向'/(k+'_envelope4.json'));assert guard['frames']==20 and not guard['new_disagreements']
        inertia=load(L/'惯量'/(k+'.json'));assert inertia['build']==b and inertia['compiled'][0]['nq']==30
        assert load(L/'量规'/(k+'.json'))['assembly']==b
        j,=[row for row in cable['checked']if row['model']==k]
        assert j['assembly']==b and j['wired_geometry']==32 and j['spare_geometry']==96 and j['receptacle_to_plug']==128
        assert j['pin_pairs']==(0 if k in ('A','B')else 128) and j['link_error_mm']<1.e-6
        for hz in (7680,15360,30720):
            path=L/'装配台架'/f'{k}_free_{hz}.json'
            if strict and corrected:assert path.is_file(),path
            if path.is_file():
                y=load(path);assert y['source_nq']==30 and y['source_sha']==b and y['isolated']
                assert y['cycle_ok'] and not y['alerts'] and y['end_clear']and y['hold_min_shoulder_N']>0
                assert not y['tighten']['in_travel']
                assert y['loosen']['n']==len([o for o in y['loosen']['events']if o['kind']=='行程中'])
                if k in ('A','B'):
                    # The no-pin target is a falsifiable validation point.
                    assert y['loosen']['n']==3,(path,'manual no-pin observation not matched')
                assert y['mesh_sha']==load(G/'装配台架'/path.name)['mesh_sha']
    if corrected and not (L/'台架显示.json').is_file():
        assert not strict
    else:fixture_view(L,corrected,strict)
    for h,p in load(ad/'模型/显示网格/来源.json').items():
        assert sha(root/p['source'])==h and sha(ad/'模型/显示网格'/(h+'.npz'))==p['display']
    assert load(L/'密封来源.json')['out']==sha(L/'同轴密封参考.csv')
    check_suite(L,m,corrected,strict)
def fixture_view(L,corrected,strict):
    fixture=load(L/'台架显示.json')
    page=ad/('双向转动.html'if corrected else'止推修正前检具.html')
    assert fixture['display']==sha(page)
    assert fixture['generator']==sha(ad/'程序/辨识/交付/台架页.py')
    assert fixture['template']==sha(ad/'程序/辨识/交付/转动.in')
    app=json.JSONDecoder().raw_decode(page.read_text().split('const book=',1)[1])[0]
    assert app['corrected_bearing']==corrected
    assert app['total']==len(fixture['checked'])
    if strict and corrected:assert len(fixture['checked'])==12
    for item in fixture['checked']:
        model=item['model'];clock=item['hz'];node=app['sets'][model][str(clock)]
        path=L/'装配台架'/f'{model}_free_{clock}.json'
        rig=load(path)
        assert sha(path)==item['trial'] and rig['record_sha']==node['data_sha']
        if corrected:
            detail=L/'阻力复核'/path.name;test=load(detail)
            assert node['geometric']==sha(detail) and test['report']==sha(path)
            assert test['code']==sha(ad/'程序/转矩时间.py')
            assert test['bound']['projected_script']==sha(ad/'程序/脱牙界限.py')
            assert test['limit_sweep']==40
            for title,digest in test['tables'].items():assert sha(detail.with_name(detail.stem+'_'+title+'.csv'))==digest
            cert=test['bound']['projected']
            assert cert['positive_forces_after']==cert['intersections_after']==0 and cert['smallest_positive_mm']>0.
            assert test['bound']['event_labels_same']and node['exitAngle']==cert['disjoint_through_end_deg']
            assert test['bound']['withdrawal']['band']['zero_through_end']
            if model in ('C','TE'):
                for k in ('mouth','insulator'):assert test['bound']['withdrawal']['pin'][k]['zero_through_end']
            if 'fullTrial'in node or (strict and clock==7680):
                extra=L/'分离复核'/path.name;doc=load(extra)
                assert doc['reference_record']==rig['record_sha']and sha(extra)==node['fullTrial']
                assert doc['unchanged_rows']==rig['steps'] and doc['fully_separated']==node['fullExit']
                assert doc['last_force_N']==0. and doc['axial_upper_at_exit_mm']<0. and doc['fully_separated']
                assert doc['loaded_min']==node['holdReal']and doc['actual_hold']
                assert sha(extra.with_suffix('.csv'))==doc['evidence'] and not doc['rescored']
        for mode in ('tighten','loosen'):
            v=node[mode];a=rig[mode]
            assert v['number']==(a['in_travel'] if mode=='tighten'else a['n'])
            assert len(v['events'])==len(a['events'])
            for b,c in zip(v['events'],a['events']):
                close(b['ms'],c['duration_ms']);close(b['deg'],c['deg'])
            samples=base64.b64decode(v['data'],validate=True)
            assert len(samples)==v['retained']*36
            last=-1.
            for record in struct.iter_unpack('<9f',samples):
                assert all(map(math.isfinite,record))and last<record[0]
                last=record[0]
            close(last,v['duration'],.00001)
def check_suite(L,m,corrected,strict):
    report=load(L/'统计.json');records=report['data']
    assert report['corrected_bearing']==corrected
    wrist=load(L/'腕部安装.json');face=load(L/'腕部贴合.json')
    assert wrist['builder']==sha(ad/'程序/辨识/回放/腕座.py') and wrist['relative_dofs']==0
    assert face['wrist_file']==wrist['display']==load(L/'场景构建.json')['wrist']
    assert face['script']==sha(ad/'程序/辨识/回放/安装核对.py')
    assert len(face['seats'])==3 and face['arm_face_shared_mm2']>300.
    for pair in [*face['seats'],face['flange'],face['plate']]:
        assert pair[0]['intersects']and not pair[2]['intersects']and pair[2]['gap_mm']>1.e-8
        assert pair[1]['intersects']or 0.<=pair[1]['gap_mm']<=1.e-8
    assert report['paired'] and len(report['labels'])==32
    assert report['script']==sha(ad/'程序/辨识/回放/汇总.py')
    assert report['diagnostics']==sha(ad/'程序/辨识/回放/读诊断.py')
    tags=set(records)
    if corrected:
        saddle=load(L/'支架贴合.json')
        assert saddle['assembly_data']==wrist['display'] and 0.<saddle['plate_overlap_mm2']<=saddle['nominal_footprint_mm2']
        assert saddle['program']==sha(ad/'程序/辨识/回放/支架贴合.py') and saddle['source']==sha(ad/'程序/辨识/回放/腕座.js')
        assert saddle['body_side_area_mm2']==120. and saddle['coupler_x_clearance_mm']>0.
        voting=load(L/'快速筛查/判据对照.json')
        assert voting['program']==sha(ad/'程序/快速筛查.py') and not voting['rescored']
        for name,signature in voting['vote_files'].items():assert signature==sha(L/'许可路径'/name)
        for name,signature in voting['summaries'].items():
            src=L/'快速筛查/原记录'/name
            assert signature==sha(src)
            meta=load(src)
            assert meta['script'] in (voting['program'],'dacc31ef9118f8022a057ea244631938d2f5f0740eee50a7a532c3c958de6bec') and not meta['score_changed']
            assert meta['result']==records[name[:-5]]['result']
        scans=L/'针高敏感性'
        gpu=load(scans/'汇总.json')
        assert gpu['program']==sha(ad/'程序/辨识/针高扫描.py')and gpu['cuda']==sha(ad/'程序/辨识/针高扫描.cu')
        assert gpu['source']==sha(root/'J599-S3/模型/力学/pin.csv')and gpu['layout']==sha(root/'J599-S3/模型/contacts.csv')
        assert gpu['cpu_checked']==41 and gpu['grid_peaks_only']and gpu['terminal_lookups']==128*gpu['depths']*gpu['shapes']
        assert gpu['csv']==sha(scans/'分布.csv') and len(csvrows(scans/'分布.csv'))==gpu['shapes']
        for field in ('cpu_max_error_N','cpu_max_error_Nmm','max_error_at_returned_peak_N','max_error_at_returned_bend_Nmm'):
            assert 0.<=gpu[field]<1.e-7
        for name in ('C_L01','TE_L09'):
            src=L/'终检视野'/(name+'.json')
            view=load(src);sample=load(L/'许可前视野'/(name+'.json'))
            assert view['generator']==sha(ad/'程序/辨识/终检视野.py') and view['fit_source']==sha(ad/'程序/辨识/后环测高.py')
            assert sample['source']==sha(src) and sample['program']==sha(ad/'程序/辨识/开手复测.py') and not sample['scored']
            assert sample['reads'][-1]['estimate']==view['readouts'][0] and sample['fit']==view['fit_source']
            assert view['results']==sample['result']==records[name]['result']
        dpath=L/'同握支承/C_L01.json';pair=load(dpath)
        assert pair['origin']==records['C_L01']['result']and pair['model']==records['C_L01']['modelsha']
        assert pair['source']==sha(ad/'程序/辨识/同握判读.py')and pair['launch']==sha(ad/'程序/辨识/同握对照.py')
        assert pair['brake_sha']==sha(dpath.with_suffix('.csv')) and not pair['rescored']
        assert pair['common_before_change']==33863 and len(pair['source_streams'])==6
        assert all(q['first_change']is None or q['first_change']>=q['common_prefix']for q in pair['source_streams'].values())
        assert all(q['stop_max_N']==0 and q['approved'] for q in pair['windows'])
        assert len({q['decision_integration_step'] for q in pair['windows']})==2
        assert pair['common_600_change_N']>pair['comparison_scale_N']
    if corrected:
        original_votes=load(L/'许可路径'/'M2对照.json')
        assert len(original_votes['examples'])==sum(original_votes['approved_routes'].values())==32
        assert all(d['program']==sha(ad/'程序/辨识/许可路径.py')and d['approved']==1 for d in original_votes['examples'])
    if strict:
        assert tags==set(p.stem for p in (L/'导帧').glob('*.json'))==set(p.stem for p in (L/'整程').glob('*.json'))
        if corrected:
            expected={f'{v}_L{i:02}'for i in range(1,33)for v in ('C','TE')}|{'A_L05','B_L05','A_L07','B_L07'}
            assert tags==expected,sorted(expected-tags)
        else:
            # All legacy trials in the frozen roster are retained, separately
            # from corrected scores. Unstarted originals were not run.
            expected=set(load(L/'原止推对照清单.json')['cases'])
            roster=load(L/'原止推对照清单.json')
            retired=roster['incomplete_controls']
            assert set(retired)=={'C_L04','C_L06','C_L07'}and not (set(retired)&tags)
            assert all(x['scored']==False and len(x['raw_prefix'])==64 for x in retired.values())
            assert len(expected)==roster['registered_before_change']==34 and tags|set(retired)==expected
            assert len(tags)==31
    for file in ('逐例整程','逐例指力','逐例接触和线束'):
        rows=csvrows(L/(file+'.csv'))
        assert len(rows)==len(tags) and tags==set(row['配置']+'_L'+row['编号']for row in rows)
    for row in csvrows(L/'逐例指力.csv'):
        obj=records[row['配置']+'_L'+row['编号']]
        for n,window in enumerate(('瞬时','1ms','10ms','100ms')):
            for i in range(3):close(float(row[f'F{i+1}_{window}_N']),obj['force'][n][i],1.e-7)
    for case,a in records.items():
        key=case+'.json';d=load(L/'整程'/key)
        sid=d['variant'];build=m['models'][sid];truth=d['receipt']
        assert d['name']==case==sid+'_L'+d['code']and d['model']==build['model_sha']==a['modelsha']
        assert d['controller']==build['original_control']and d['mission']==build['original_sequence']and d['evaluator']==build['original_score']
        assert truth['matching_scene'] and truth['matching_harness'] and truth['matching_settings'] and d['paired_control']
        assert d['original_grade']=='SEATED_AND_LOADED'and d['grade']==a['outcome']
        assert a['pass_all']==d['passed']==(d['grade']=='SEATED_AND_LOADED')
        assert d['pin_pairs']==(0 if sid in ('A','B')else 128)
        assert a['result']==truth['trial_result']and a['force'][0]==d['forces']['峰N']
        assert d['wire']['nodes']==33 and d['wire']['cores']==32 and d['wire']['clock_hz']==240
        assert d['wire']['frames']==d['hand_cable']['记录数']and d['wire']['max_root_error_mm']<1.e-6
        assert bool(d['orbit'])==(d['lab']=='轨道')
        for group,h in d['records'].items():assert sha(L/group/key)==h
        assert not d['warnings'] and not d['outside_tables'],case
        view=load(L/'导帧'/key);audit=load(L/'显示回读'/key)
        assert view['proof']==sha(L/'整程'/key) and view['source']==d['animation_input']
        assert audit['case']==view['payload'] and audit['frames']==view['n']and audit['channels']==78
        assert audit['nodes']==33 and audit['trial']==truth['trial_manifest']
        assert audit['coordinate_error_mm']<.0250001 and audit['peak_error_N']<.0001
        hand=load(L/'手臂安装'/key)
        assert hand['model']==d['model'] and hand['wrist']==wrist['display'] and hand['frames']==view['n']
        assert hand['rigid_error_mm']<1.e-8 and hand['source']==view['payload']
        if corrected:
            camera=load(L/'腕座视场'/key);volume=load(L/'腕座净空'/key)
            assert camera['mount']==volume['mount']==wrist['display']
            assert camera['record']==truth['current_input'] and volume['source']==truth['trial_manifest']
            assert camera['code']==sha(ad/'程序/辨识/回放/腕座视野.py')
            assert volume['program']==sha(ad/'程序/辨识/回放/腕座净空.py')
            assert volume['last_physics_step']==d['steps'] and volume['relative_dofs']==0
            cable=volume['wire']
            assert cable==a['root_steps']and cable['source']==d['wire']['wire_record']
            assert cable['step_N']>=cable['sample_N']-1.e-9 and cable['step_Nm']>=cable['sample_Nm']-1.e-9
            if cable['additional_frame']:
                assert cable['additional_frame']==sha(L/'取件末态'/key)and cable['missed_poses']==0
                replay=load(L/'取件末态'/key)
                assert replay['steps']==d['steps']and replay['identical']['harness.f64']==cable['source']
                assert replay['program']==sha(ad/'程序/辨识/取件末态.py')
            if camera['unresolved_exposures']:assert (L/'相机二查'/key).is_file(),case
            if volume['unresolved']:assert (L/'腕座二查'/key).is_file(),case
            bearing=load(L/'全程止推'/key);assert bearing['model']==d['model']and bearing['source']==a['result']
            assert bearing['records']==d['steps']==sum(u['steps']for u in bearing['stages'].values())
            assert bearing['records']==a['bearing']['steps']and not bearing['rescored']
            assert bearing['code']==sha(ad/'程序/辨识/全程止推.py')
            close(bearing['pressure_high_N'],a['bearing']['peak'],1.e-10)
            assert bearing['clear_gap_steps']==a['bearing']['clear']==sum(u['force_in_clear_gap_steps']for u in bearing['stages'].values())
            assert bearing['samples']==sha(L/'全程止推'/(case+'.csv'))
            if (L/'中断重验'/key).is_file()or (strict and case in ['C_L03','C_L07','C_L13','TE_L03','TE_L07','TE_L13']):
                restored=load(L/'中断重验'/key)
                assert restored['model']==d['model'] and restored['manifest']==truth['trial_manifest']
                assert restored['result']==a['result']and restored['input']==truth['current_input']
                assert restored['program']==sha(ad/'程序/辨识/前缀复核.py')and not restored['rescored']
                assert restored['injected_bytes']==0 and len(restored['same_seam_fields'])==5
                assert restored['compared_bytes']==sum(x['n']for x in restored['checks'].values())
            if (L/'手线复核'/key).exists():
                review=load(L/'手线复核'/key)
                assert review['manifest']==truth['trial_manifest']and review['result']==a['result']
                assert review['script']==sha(ad/'程序/辨识/手线证据.py') and not review['rescored']
                for part in review['covered']:
                    assert part['posthoc_sha']==sha(L/'手线细查'/(case+'_'+part['link']+'.json'))
                    close(part['discrete_lower_mm']-review['capsule_additional_mm'],part['capsule_lower_mm'])
            assert bearing['sensor_stage_rows'] and abs(bearing['start_play_mm'])<=.5
            for u in bearing['stages'].values():
                assert u['play_pressure_max_error_N']<1.e-6 and u['new_contact_first_step_count']==u['plus_face_closing_count']+u['minus_face_closing_count']
                assert u['new_contact_first_step_positive_force_count']<=u['new_contact_first_step_count']
                assert u['frictionless_first_touch_count']==0
        if a.get('self_distance'):
            s=load(L/'线束自距'/key);e=a['self_distance']
            assert s['input']==truth['current_input']and s['run']==truth['trial_manifest']
            assert s['python']==sha(ad/'程序/辨识/线束自距.py')and s['cpp']==sha(ad/'程序/辨识/线束自距.cpp')
            assert s['frequency']==240 and s['anchors']==d['wire']['frames']
            for part,count in [('self_distance',435),('fan_return',52),('fan_included',435)]:
                w=s[part];assert w['pair_checks']==count*s['anchors']
                assert w['physical_envelope_lower_mm']<=w['saved_anchor_lower_mm']<=w['saved_anchor_upper_mm']
                assert w['link_a']+3<=w['link_b']<32 and w['max_bracket_width_mm']>=0
                assert (w['unresolved_intervals']==0)==(w['physical_envelope_lower_mm']>0)
            close(s['fan_included']['physical_envelope_lower_mm'],e['bound'])
            close(s['self_distance']['physical_envelope_lower_mm'],e['uniform'])
            close(s['original_all_lower_mm'],e['original'])
            assert s['fan_included']['unresolved_intervals']==e['uncertain']
        if a.get('observer'):
            obs=load(L/'反馈'/key);assert obs['result']==a['result'] and obs['run']==truth['current_input']
            assert obs['decision']['独立重放最大差']==0 and obs['decision']['采样量化时钟一致']
        if a.get('refine'):
            k=load(L/'力峰步长'/key)
            assert k['same_steps']and k['input']==truth['current_input'] and k['source']==a['result']
            if corrected and (strict or (L/'峰值相位'/key).is_file()):
                phase=load(L/'峰值相位'/key)
                assert phase['code']==sha(ad/'程序/辨识/峰值相位.py')and phase['source']==sha(L/'力峰步长'/key)
                assert phase['model']==d['model']and phase['control']==k['frozen_controls']and not phase['rescored']
                for name,sig in phase['tables'].items():assert sha(L/'峰值相位'/name)==sig
                assert [x['factor']for x in phase['rows']]==[1,2,4,8,16,32,64]
                for x,w in zip(phase['rows'],k['measured']):
                    close(x['peak_N'],w['maximum'][k['kit_digit']-1]);close(x['force_norm_integral_Ns'],w['impulse'][k['kit_digit']-1])
            for ext,col in [('.csv','table'),('_接触.csv','peak_contacts'),('_窗口.npz','local_series')]:
                assert sha(L/'力峰步长'/(case+ext))==k[col]
        if a.get('joint'):
            seal=load(L/'端面密封'/key)
            assert seal['input']==truth['current_input'] and seal['physical_steps']==d['force_check']['thread']['steps']
            assert seal['step_input']==d['force_check']['thread']['thread_sha']
            assert d['force_check']['gap_pressure_steps']==0 and a['mismatch']==0,case
            for folder in ('起牙','起牙相位'):
                test=load(L/folder/key)
                assert not test['partial']and test['run_id']==truth['trial_manifest']
        if d['hold']:
            if corrected:
                detail=load(L/'许可路径'/key)
                assert detail['case']==case and detail['result']==a['result'] and detail['manifest']==truth['trial_manifest']
                assert detail['controller']==d['mission']and detail['program']==sha(ad/'程序/辨识/许可路径.py')
                assert detail['approved']==sum(row['approved'] for row in detail['windows']) and not detail['rescored']
                terminal=load(L/'末态力平衡'/key)
                assert terminal['program']==sha(ad/'程序/辨识/撤手平衡.py') and terminal['result']==a['result']
                assert terminal['source']==d['model'] and terminal['trial']==truth['trial_manifest']
                assert sha(L/'末态力平衡'/key)==a['equilibrium']['sha'] and not terminal['rescored']
                close(terminal['min_rim_gap_mm'],a['equilibrium']['gap'])
                assert terminal['end_stop_N']==d['hold']['stop_normal_sum_N']
            state=load(L/'撤手条件'/key)
            assert state['actual']['input']==truth['current_input']
            assert state['actual']['manifest']==truth['trial_manifest']
            assert state['reference']['result']==truth['original_result']
            assert state['actual']['stop_seen']==d['checks']['seat_reaction_seen']
            assert state['simulation_approved_without_seating']==a['release']['missed']
            if strict or a['release'].get('brake'):
                u=load(L/'回矩窗口'/key)
                assert u['program']==sha(ad/'程序/辨识/回矩窗口.py') and u['approved']==sha(L/'撤手条件'/key)
                assert u['result']==a['result'] and u['authority']==len(state['actual']['approved'])
                windows=[q for q in u['windows']if q['used_for_approval']]
                assert len(windows)==u['authority']
                for z,b in zip(windows,state['actual']['approved']):
                    assert z['turn']==b['turn'] and z['brake']['packets']==24 and z['moving']['packets']==180
                    close(z['lever_mm'],-1000.*z['braked_Nm']/z['braked_N'],1.e-7)
                    close(z['lever_mm'],b['lever_mm'],1.e-7)
                    close(z['spread_mm'],b['uncertainty_mm'],1.e-7)
        if a.get('approach'):
            guide=load(L/'连续导向'/key);cert=load(L/'解析导向'/key)
            assert guide['run_id']==truth['trial_manifest']and cert['continuous']==sha(L/'连续导向'/key)
            assert sum(guide['counts'].values())==guide['lp_samples']==len(cert['poses'])
            assert all(g['lp_count']+g['eliminated']==6*930 for g in guide['diagnostics'])
        if d['hold'] and ((strict and corrected) or a.get('extension')):
            y=load(L/'撤手延长'/key)
            assert y['same_first_3s']and y['steps']==460800 and not y['rescored']
            assert y['source']==d['model'] and y['from_result']==a['result']
            if corrected:
                assert y['origin']==sha(L/'保持起点'/key)and y['program']==sha(ad/'程序/辨识/校正保持.py')
                assert y['extra_packets']==57*240 and y['late_resets']>=0 and y['late_positive_alarms']>=0
                assert y['late_control_ok']==(y['control_code']==0 and y['decision']=='recorded' and not y['warnings'] and y['late_positive_alarms']==0)
                assert y['physical_supported']==y['window'][-1]['supported']==a['extension']['full']
                assert y['combined_supported']==a['extension']['combined']==(y['physical_supported'] and y['late_control_ok'])
                assert y['clear_gap_force_N']<=y['open_gap_force_N']and y['play_pressure_max_error_N']<1.e-6
                init=load(L/'保持起点'/key)
                assert set(y['recorded'])==set(init['streams'])==set('guard physical poses forces sensing bearing'.split())
                for label,stream in y['recorded'].items():
                    source=init['streams'][label]
                    assert stream['shared']==source['entire'if y['from_start']else'shared']
                    assert stream['same_rows']==source['entire_rows'if y['from_start']else'same_rows']
                if y['history_sha']:assert y['history_sha']==sha(L/'延长复核记录'/key)
        if d['passed']:
            assert d['pin_pairs']==128 and d['released']and d['force_check'].get('original_contact_window',d['force_check']['fully_supported'])
            assert d['hold']['steps']==23040 and all(d['checks'].values())
    for v in ('C','TE','A','B'):
        q=report['totals'][v];batch=[r for r in records.values()if r['model']==v]
        assert len(batch)==q['completed'] and sum(a['pass_all']for a in batch)==q['passed']
    page=(ad/('止推修正核验.html'if corrected else'双环境核验.html')).read_text()
    live=json.JSONDecoder().raw_decode(page.split('const record=',1)[1])[0]
    assert live.pop('linked')==False and live==report
    src=(ad/'接触与装配核验.html').read_text()
    assert sha(L/'统计.json')[:24]in src
    assert src.count('class="sheet"')==14
    file=(ad/'双模型核验.pdf').read_bytes()
    assert file.startswith(b'%PDF-')and len(file)>250000 and b'file:/'not in file
    print('L verification',len(records),'matched trials and replay packets;',sum(q['pass_all']for q in records.values()),'passed')
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--strict',action='store_true')
    opt=a.parse_args()
    files();static();local();turns();study(opt.strict,False);study(opt.strict,True)
    evidence=load(V/'L定版/同窗显示.json')
    assert evidence['display']==sha(ad/'止推对照.html')
    assert evidence['script']==sha(ad/'程序/辨识/交付/止推页.py')and evidence['layout']==sha(ad/'程序/辨识/交付/止推.in')
    for key,tag in [('C','C_L05_13_13'),('TE','TE_L09_58_61')]:
        a=load(V/'L整程/同窗止推'/(tag+'_original.json'));b=load(V/'L定版/同窗止推'/(tag+'_corrected.json'))
        assert a['station']==b['station']==evidence['inputs'][key]['station']
        assert a['reference']==b['reference'] and a['unchanged_controller']==b['unchanged_controller']
        for h in a['samples'].values():assert h['original_prefix_rows']==h['rows']
        assert b['peak_abs_pressure_error_N']<.0001 and b['steps_open_at_1e_7_mm']==0
