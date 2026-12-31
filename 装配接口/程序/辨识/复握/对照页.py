"""Offline dashboard. Fresh trials, local episodes and the original registrations
are never pooled. All values come from checked summaries."""
from pathlib import Path
import hashlib,json,sys,html
here=Path(__file__).resolve().parent;root=here.parents[2];ev=root/'验证/换抓'
def read(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def payload(local):
    data=[];cases=[]
    title={'A':'J599 · 无针空座','B':'J599 · 无针有插孔','C':'J599 · 满针','TE':'TE · 满针'}
    methods=[('联试验证','余隙复证','联试/','_G'),('静置验证','探测前复核','静置/','_S'),('投影验证','试提投影','投影/','_P'),('定心验证','合指前定位','定心/','_C'),('提前验证','提前换抓','提前/','_E'),('','复握','','')]
    files=[(f,label,folder,subdir,suffix)for folder,label,subdir,suffix in methods for f in sorted(
        (ev/folder/'地面/整程').glob('*.json'),key=lambda x:(x.stem!='A_L05',x.stem))]
    for f,label,folder,subdir,suffix in files:
        a=read(f);k=a['name'];proof_dir=f.parent.parent
        if local:
            if not(proof_dir/'显示回读'/f.name).exists():continue
            if not(proof_dir/'手臂安装'/f.name).exists():continue
        u=a['force_check'];window=u['window']if u else None
        peaks=a['simultaneous']
        turn=[t for t in a.get('ring_ledger',[])if t['kind']==6]
        ext=proof_dir/'离手保持'/f.name;loaded=read(ext)if ext.is_file()else None
        if loaded:assert loaded['evidence']==a['receipt']['trial_result']
        ring=[sum(x['with_0_to_3_fingers'][j]for x in turn)for j in range(4)]
        cases.append(dict(id=k+suffix,trial=k,method=label,folder=folder+'/' if folder else '',
           subdir=subdir,label=k+' · '+label,title=title[a['variant']],grade=a['grade'],time=a['elapsed'],legit=a['native_ok'],
           ext=loaded['windows'][-1]if loaded else None,ring=ring,over30=a['forces']['任一超30秒'],over15=a['forces']['任一超15秒'],
           stage=peaks,window=window,mechanical=a['mechanical_observation'],retreat=a.get('actual_retreat_mm'),checks=a['checks'],
           turns=turn,alarm=[v for v in a.get('events',[])if int(v['event'])>0],source=sha(f),reason=a['reason'],key=a['case'],
           pin=a['pin_pairs'],late_contact=bool(a['cable_ledger']['events']),equivalent=a.get('post_hoc_suffix',{}).get('all_equal')))
    for name,desc in [('A_L05_active','复握'),('A_L05_shift','回腕偏移 0.2°'),('A_L05_brake','腕机限转'),
            ('C_L01_active','复握'),('TE_L09_active','复握'),('TE_L09_phase','按槽位复位'),('TE_L09_rear','复位并外移'),('TE_L09_pair','两指对槽')]:
        f=ev/'终检'/(name+'.json');r=read(f)
        assert r['scored']==False and r['fresh_start']==False
        g=r['terminal'];k=r['case'];s=r['second'];t=g['stages'];hold=r['hold']
        st=next(a for a in t if a['index']==int(r['regrasp'][0]['open']))
        end=next(a for a in t if a['index']==int(r['regrasp'][-1]['open']))
        data.append(dict(id=k,name=name,title=title[k.split('_')[0]],desc=desc,overall=g['peak_finger_F123_N'],second=s['peak_finger_F123_N'],
          avg=s['mean_peak']['100'],start=st['depth_mm'],end=end['depth_mm'],distance=end['depth_mm']-st['depth_mm'],left=15.0114-end['depth_mm'],
          fixed=s['flange_steps'],alarm=len(r['alarms']),view=r['views'],hold=hold['min_stop_N']if hold else None,stages=t,
          obs=r['held_after_retreat'],auth=r['release_permitted'],retreat=r['release_to_end_z_mm'],original=[int(x['original'])for x in r['regrasp']],
          source=sha(f),proof=hold,shared=r['common_high_rate'],reference=g['turn']))
    b=[]
    for key,desc in [('shoulder5','原支承对照'),('light','低载复握')]:
        f=ev/'整段'/('B_L05_'+key+'.json');r=read(f);x=r['measurements']
        b.append(dict(label=desc,grip=x['peak_finger_F123_N'],feed=x['stages'][-1]['depth_mm']-x['start_depth_mm'],
                      stop=x['peak_stop_N'],alarm=len(r['alarm']),sha=sha(f)))
    old=read(ev/'原控制收尾.json')
    for k,v in old['results'].items():
        f=root/'验证/L定版/整程'/(k+'.json')
        assert v['record']==sha(f)
    jig=read(ev/'轴向/换向分解.json')
    turns=[q for q in jig['returns']if q['initial_reference_deg']==103 and q['hz']==64000]
    pulses=[]
    for base_dir,cap in [(ev/'地面','复握'),(ev/'提前验证/地面','提前换抓'),(ev/'静置验证/地面','探测前复核'),(ev/'定心验证/地面','合指前定位'),(ev/'联试验证/地面','余隙复证')]:
        for file in sorted((base_dir/'瞬态').glob('*_peak_*.json')):
            row=read(file)
            if not len(row['rows'])==7:continue
            pulses.append(dict(case=row['case'],label=cap,stroke=row['stage'],data=[dict(level=q['factor'],
                peak=q['peak_N'],ms=q['average_peak_1ms_N'],long=q['average_peak_10ms_N'],integral=sum(q['impulse_Ns']))for q in row['rows']]))
    match=read(ev/'轴向/双向边界.json')
    travel=[]
    for u in read(ev/'轴向/实转与回腕.json')['motion']:
        g=u['largest_open_reset']or {}
        h=u['largest_loaded_reversal']or {}
        travel.append(dict(label=u['label'],case=u['trial'],negative=len(u['commanded_negative']),
           reset=g.get('hand_seat_deg'),nut=g.get('ring_body_deg'),loaded=h.get('ring_body_deg'),
           excursion=u['largest_backward']['ring_body']['ring_body_deg'],intra=u['max_within_step_deg']))
    rep=read(ev/'对槽/同姿方案.json')
    te=[]
    for key,label in [('replay','两指对槽'),('carry','主旋保持原握力目标'),('paced','依载荷推进指令')]:
        if key not in rep['cases']:continue
        trial,stats=rep['cases'][key]
        te.append(dict(label=label,p=stats['peak'],under=stats['over30_s'],ms=max(stats['mean_ms']['100']),
             travel=trial['retained_since_turn_mm'],after=trial['after_open_mm'],stop=trial['stop_peak_N'],
             command=trial['wrist_cmd_deg'],actual=trial['shots']['223']['sleeve_deg'],
             proof=trial['shots']['225']['sleeve_deg'],duration=stats['steps']/7680,
             release=int(trial['last_decision']['release'])))
    cr=read(ev/'恒握/C_L01.json')
    cf=[dict(label=label,p=r['peak_by_finger_N'],ms=max(x['mean_ms']['100']),travel=r['retained_mm'],
       after=r['last_mm'],stop=r['peak_stop_N'],release=int(r['gate']['release']),duration=x['steps']/7680)for r,x,label in
       zip([cr['before'],cr['after']],cr['loads'],['原增握','保持原握力目标'],strict=True)]
    grip=read(ev/'抓取对照/A_L09.json')
    prior=read(ev/'余隙/最后一抓.json')['records'];adjust=read(ev/'余隙/牵引复核.json')['record']
    end=[]
    for label,q in zip(('随腕矩增握','主旋用固定参考','复探也用固定参考','复探按牵引需求分配'),prior+[adjust],strict=True):
        end.append(dict(label=label,travel=q['stages']['255']['actual_deg'],torque=float(q['pulse']['drive_Nm']),
            peak=max(q['peak_N']),depth=q['stages']['253']['depth_mm'],opened=q['stages']['258']['stop_min_N'],
            released=q['first_open']['release']=='1',kept=q['mechanical']))
    face=[]
    for case,rows in [('A01',read(ev/'余隙/A_L01_受载姿态.json')['observations']),('A05',read(ev/'余隙/A_L05_受载姿态.json')['observations']),
                      ('A09',read(ev/'余隙/同一姿态.json')['summary'])]:
        face.append(dict(label=case,series=[dict(gap=q['gap_mm'],count=q['count'],both=q['clear'])for q in rows if q['gap_mm']in (0.,.025,.05,.10,.15,.20)]))
    assert all(len(v['series'])==6 for v in face)
    c_cases=[]
    for name,label in [('original','按环角回握'),('project','按合力分配'),('follow','按环角限转'),('brake','腕矩回落时制动')]:
        trial=read(ev/'合力/回落对照.json')['actual']if name=='brake'else read(ev/'合力'/('继承_'+name+'.json'))['after']
        w=trial['during']
        c_cases.append(dict(label=label,command=float(trial['policy'][0]['wrist_deg']),ring=trial['moments'][0]['ring_deg'],
                feed=trial['retained_mm'],peak=max(w['peak_finger_F123_N']),hold=max(w['mean_peak']['100']),valid=trial['gate']['valid']=='1',
                release=trial['gate']['release']=='1',stop=w['peak_stop_N']))
    envelope=next(q['frames']for q in read(ev/'合力/法压上界.json')['cases']if q['case']=='随环限转')
    multi=ev/'联试验证/地面/峰段核查/汇总.json'
    check=read(multi)['levels']if multi.is_file()else []
    switch=[]
    if (multi.parent/'敏感峰.json').exists():
        d=read(multi.parent/'敏感峰.json')
        for k in [1,64,128,256]:
            z=next(t for t in d['levels']if t['factor']==k)
            switch.append(dict(factor=k,lead=0.,peak=z['peak'],at=z['peak_at_us'][2]))
        for f in sorted(multi.parent.glob('提前切换*.json'),reverse=True):
            a=read(f);z=a['records'][-1]
            switch.append(dict(factor=z['factor'],lead=a['earlier_s']*1000,peak=z['peak'],at=z['time_F3_us']))
    return dict(switchways=switch,check=check,cx=c_cases,cap=envelope,renew=end,views=face,assay=te,constant=cf,grip=grip['profiles'],epochs=travel,reverse=[u for u in match['samples'] if u['hz']==64000],episodes=data,full=cases,b=b,local=local,baseline=len(old['results']),deferred=len(old['pending']),pulses=pulses,
       turns=turns,pulls=[q for q in jig['pulls']if q['hz']==64000 and q['pull_N']==20])
def generate(path,local):
    j=json.dumps(payload(local),separators=(',',':'),ensure_ascii=False,allow_nan=False)
    page=here.joinpath('复握视图.in').read_text().replace('@@data@@',j.replace('</','<\\/'))
    path.parent.mkdir(exist_ok=True,parents=True);tmp=path.with_suffix('.part')
    tmp.write_text(page);tmp.replace(path)
    print(path.name,len(j),sha(path)[:15])
if __name__=='__main__':
    assert __debug__
    generate(root/'地面算法验证.html',False)
    if len(sys.argv)>1:generate(Path(sys.argv[1])/'装配对照.html',True)
