"""Same-state controls on tight loaded turns. No scores, no case fitting.
Always align complete action samples within their independent rollouts.
Check the unmodified authority, observables, action boundary and clock.
"""
from 进度 import *
from 控制身份 import identity
from 接触扇区 import get
from 分支复查 import audit as branch_check
from 受力全窗 import worst
from 运动测矩 import restored
from 指令 import once
from 持握 import change_pinch
from 共同带载 import release,approach
from 齿面传力 import purchase

pressures={'effort_entry','flank_entry','live_support','flank_normal','flank_spring','coherent_return','coherent_rate','confirmed_seal','settled_share','rim_reserve'}
views={'paired_view':'confirmed_seal','paired_window':'rim_reserve','guided_unload':'rim_reserve','clear_lift':'rim_reserve','sector_load':'rim_reserve','ready_load':'rim_reserve','rebound_lift':'rim_reserve','pivot_rim':'rim_reserve'}
control=pressures|{'phase_grid','takeup_rate','palm_credit'}|set(views)
def sources():
    return [
        ('P55','C_L05','seal_mode','phase_grid',179,213,208),
        ('P59','C_L17','seal_mode+full_sector','phase_grid',209,228,223),
        ('P55','C_L05','seal_mode','phase_grid',179,213,193),
        ('P58','C_L03','indexed_seal','traction_view',179,198,193),
        ('P57','C_L13','indexed_seal+phase_grid','phase_grid',254,273,268),
        ('P60','C_L09','','phase_grid',178,228,208),
        ('P60','C_L09','','phase_grid',178,228,223),
    ]

def confirm(v,mode,program):
    # Compare both distinct control files with the registered P62.
    driver=(cmodel('P62')/'finish/continuous.cpp').read_text()
    header=(cmodel('P62')/'control/load_guard.hpp').read_text()
    original=mode
    mode=views.get(original,original)
    if mode=='palm_credit':driver=purchase(driver)
    if mode=='takeup_rate':driver=approach(driver)
    if mode=='live_support':driver=release(driver)
    if mode in ('coherent_rate','confirmed_seal','settled_share','rim_reserve'):
        from 载荷恢复 import gradual
        driver=gradual(driver)
    if mode=='coherent_return':
        from 载荷恢复 import synchronized
        driver=synchronized(driver)
    if mode in ('confirmed_seal','settled_share','rim_reserve'):
        from 共同带载 import seal_state
        driver=seal_state(driver)
    if mode in ('settled_share','rim_reserve'):
        from 载荷恢复 import settle
        driver=settle(driver)
    if mode=='rim_reserve':
        from 载荷恢复 import tactile
        driver=tactile(driver)
    if original in views:
        from 终检视角 import select
        driver=select(driver)
        if original in ('guided_unload','clear_lift','sector_load','ready_load','rebound_lift','pivot_rim'):
            from 松力先抬 import synchronized
            driver=synchronized(driver)
            if original in ('clear_lift','sector_load','ready_load','rebound_lift','pivot_rim'):
                from 松力先抬 import early
                driver=early(driver)
                if original in ('sector_load','ready_load','rebound_lift','pivot_rim'):
                    from 承力行程 import gate
                    driver=gate(driver)
                    if original in ('rebound_lift','pivot_rim'):
                        from 松力先抬 import recovery
                        driver=recovery(driver)
                        if original=='pivot_rim':
                            from 抵肩不复压 import orient
                            driver=orient(driver)
    assert mode in control
    if mode in pressures:
        changed=change_pinch(mode,header)
        if mode in ('confirmed_seal','settled_share','rim_reserve'):
            key='inline thread_local bool fresh_proof=false;'
            header=once(header,key,key+'\ninline thread_local bool recontact=false;')
        assert changed!=header and header[:header.index('                    if(turn)nominal=19.6;')]==changed[:header.index('                    if(turn)nominal=19.6;')]
        if mode in ('flank_normal','coherent_return','coherent_rate','confirmed_seal','settled_share','rim_reserve'):
            old='const double gap=(.16282*19.6-.07803*z)/stiff[k];'
            header=once(header,old,old.replace('19.6','nominal'))
        assert changed[changed.index('                    if(x.proof){\n                        // Equal tangential'):]==header[header.index('                    if(x.proof){\n                        // Equal tangential'):]
        header=changed
    assert hashlib.sha256(driver.encode()).hexdigest()==program['program']
    assert hashlib.sha256(header.encode()).hexdigest()==program.get('regulator',sha(cmodel(v)/'control/load_guard.hpp'))
    for k,q in program['optics'].items():
        f=cmodel('P62')/k
        if original in views and k=='finish/光学接口.py':
            from 终检视角 import estimate
            src=estimate(f.read_text())
            if original in ('ready_load','rebound_lift','pivot_rim'):
                from 终检视角 import prepared
                src=prepared(src)
            assert hashlib.sha256(src.encode()).hexdigest()==q
        else:assert sha(f)==q
    return dict(bundle=identity(v,program),driver=program['program'],command=hashlib.sha256(header.encode()).hexdigest(),
       binary=program['binary'],view=program['optics'])

def read_action(v,t,d,j,kind):
    q=d/'记录';path=O/d.relative_to(D).with_suffix('.json')
    z=read(path)
    r=read(q/'receipt.json');p=read(d/'登记.json')
    if 'plan' in z:
        assert z['plan']==p and not z['score']and z['inputs']==r['registration']==sha(d/'登记.json')
        z=dict(z,entry=p,receipt=sha(q/'receipt.json'),grips=z['turns'],transfer=z['actuation'],
               fixture=z['fixture_steps'],held3=z['clear3'],open=bool(z['release']),scored=False)
    assert not r['scored'] and not p['scored']and not z['scored'] and not read(q/'run.json')['warnings']
    assert r['registration']==sha(d/'登记.json') and z['receipt']==sha(q/'receipt.json')
    assert z['entry']==p and p['case']==t and p.get('candidate',p.get('mode'))==kind
    info=confirm(v,kind,p['program'])
    rows=lines(q/'trace.csv.forces');which=[k for k in rows if int(k['index'])==j]
    assert len(which)==1 and int(which[0]['act'])==6
    off=sum(int(k['steps'])for k in rows if 0<=int(k['index'])<j)
    n=int(which[0]['steps']);assert n>768
    y=get(v,q/'2.f64',22)
    branch=branch_check(v,q,y,z)
    x=y[off:off+n];h=get(v,q/'thread.f64',18)[off:off+n]
    assert len(x)==len(h)==n and np.allclose(np.diff(x[:,0]),1/7680,rtol=1.e-6,atol=1.e-10)
    w=get(v,q/'trace.csv.sensing',14);w=w[w[:,1]==j]
    assert abs(32*len(w)-n)<32 and (np.diff(w[:,0])==32).all()
    guard=get(v,q/'trace.csv.guard',78);guard=guard[guard[:,1]==j]
    assert np.array_equal(guard[:,:2],w[:,:2])
    row=next(e for e in lines(q/'trace.csv.lock')if int(e['index'])==j)
    reference=float(row['open_Nm']);meter=restored(w,reference)
    observed=next(k for k in z['grips']if k['index']==j)
    f=x[:,[19,13,7]]
    peak=f.max(0);avg=[worst(y,100)[0]for y in f.T]
    assert np.allclose(peak,observed['hand_peak_N']) and np.allclose(avg,observed['hand_100ms_N'])
    assert abs(observed['max_stop']-h[:,10].max())<1.e-8
    event=[k for k in z['alerts']if int(k['index'])==j and int(k['event'])>0]
    match=next((k for k in z['transfer']if int(k['turn'])==j),None)
    permissions=[int(k['turn'])for k in lines(q/'trace.csv.regrasp') if int(k['release'])]
    assert len(permissions)<=1 and bool(permissions)==bool(z['open'])
    authorized=j in permissions
    released_here=authorized and branch['unobstructed']
    release_observed=bool(match)
    if authorized:assert release_observed
    pulse_packets=int(match['challenge_n']) if match else None
    if release_observed:assert 0<=pulse_packets<=600
    credited=None
    if match:
        # Recovery and low stance may have no allowed measurement window.
        # Keep the full drive range as a diagnostic only.
        count=int(match['approach_n'])
        assert 0<=count<=len(w)
        credited=restored(w[-count:],reference)['peak'] if count>=12 else 0.
        assert abs(float(match['approach_peak_Nm'])-credited)<1.e-7,(t,j,kind,count,credited,match['approach_peak_Nm'])
        if authorized and z['held3']:
            assert int(match['challenge_n'])==600 and int(match['current']) and int(match['above_work'])
            assert float(match['actual_work_J'])>float(match['required_J'])
            assert z['open'] and int(rows[-1]['index'])==-1 and int(rows[-1]['steps'])==23040
            assert not y[-23040:,[16,10,4,21,15,9]].any()
            tail=get(v,q/'thread.f64',18)[-23040:]
            assert len(tail)==23040 and (tail[:,[9,10,14]]>0).all() and (tail[:,13]==128).all()
    def digest(a):return hashlib.sha256(memoryview(np.ascontiguousarray(a))).hexdigest()
    out=dict(v=v,t=t,j=j,method=kind,steps=n,experiment=path.relative_to(O).as_posix(),receipt=sha(path),
       origin=sha(q/f'trace.csv.at_{j}')if off else p['signals'][f'finish/trajectory.csv.at_{j}'],program=info,
       time_s=n/7680,first_depth_mm=float(which[0]['depth0']),end_depth_mm=h[-1,16],advance_mm=observed['advance_mm'],
       measured_turn_deg=w[0,5]-w[-1,5],ring_deg=observed['relative_deg'],stop_max_N=h[:,10].max(),stop_end_N=h[-1,10],
       contact_sum_N=x[:,[16,10,4]].max(0).tolist(),contact_point_N=x[:,[18,12,6]].max(0).tolist(),
       hand_N=peak.tolist(),hand100_N=avg,above30_ms=(np.count_nonzero(f>30.,0)/7.68).tolist(),
       safety=event,arm_witness_Nm=credited,whole_stroke_peak_Nm=meter['peak'],arm_tail_Nm=w[-24:,3].mean()-reference,
       wrench_first=digest(x[:32]),thread_first=digest(h[:32]),controller_start=digest(guard[0,:43]),actual_steps=sha(q/'trace.csv.forces'),
       release_check=release_observed,pulse_packets=pulse_packets,
       pulse_complete=(pulse_packets==600 if release_observed else None),
       work=match,authorized_turn=permissions[0] if permissions else None,
       release_in_branch=(authorized if release_observed else None),free3s_in_branch=(released_here if release_observed else None),
       later_protection=sum(int(k['event'])>0 for k in z['alerts'])-len(event),
       main_grade=False,**branch,channels=dict(hand=digest(x),internal=digest(h),measurement=digest(w),command=digest(guard)))
    return out

def run():
    summary=[];base=cmodel('P62')
    fixed={k:sha(base/k)for k in ('control/wrench.hpp','finish/evaluate.py','finish/plant.hpp','physics/coupling.hpp',
       'physics/rod.hpp','physics/contact.hpp','data/grasp.xml','physics/root_bridge.hpp','finish/station.hpp','finish/departure.hpp')}
    for v,t,a,b,lo,hi,j in sources():
        assert all(sha(cmodel(v)/k)==h for k,h in fixed.items())
        src=D/v/('同抓' if a else '试段')/a/b/f'{t}_{lo}_{hi}'
        children=sorted((D/v/'同抓'/((a+'+' if a else '')+b)).glob('*/'+t+'_'+str(j)+'_*'))
        rows=[]
        if b=='phase_grid':rows.append(read_action(v,t,src,j,b))
        for child in children:
            name=child.parent.name
            if name not in control or not (O/child.relative_to(D).with_suffix('.json')).exists():continue
            rows.append(read_action(v,t,child,j,name))
        rows.sort(key=lambda p:(p['method']!='phase_grid',p['method'],p['experiment']))
        assert rows and rows[0]['method']=='phase_grid'
        for key in ('origin','wrench_first','thread_first','controller_start','first_depth_mm'):
            assert all(x[key]==rows[0][key]for x in rows),(v,t,j,key)
        for x in rows:
            for other in rows:
                if x['method']==other['method']:
                    assert x['program']==other['program'] and x['channels']==other['channels']
            print(t,j,x['method'],x['steps'],round(max(x['hand_N']),3),round(x['end_depth_mm'],6),
               round(x['stop_end_N'],2),len(x['safety']),x['free3s_in_branch'])
        summary+=rows
    folder=O/'视觉落指'
    write(folder/'同一抓复核.json',dict(source=sha(Path(__file__)),authority=spec('P62')['root'],fixed=fixed,graded=False,rows=summary))
    with (folder/'同一抓复核.csv').open('w',encoding='utf-8-sig',newline='')as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('工况 动作 方案 步数 起点深度_mm 末深度_mm 腕部转角_deg 环实转_deg F1_N F2_N F3_N F1_100ms_N F2_100ms_N F3_100ms_N 末止口_N 本抓保护 后续保护 测功包数 完成测功 本抓获准 本抓无干涉保持3秒 物理起点 控制摘要 校验文件 F1法向和_N F2法向和_N F3法向和_N F1单点法向_N F2单点法向_N F3单点法向_N 本段末物理保持3秒 法兰步数 手线记录数 干涉原因 整段含法兰F1_N 整段含法兰F2_N 整段含法兰F3_N'.split())
        for r in summary:
            out.writerow([r['t'],r['j'],r['method'],r['steps'],*[round(k,6)for k in (r['first_depth_mm'],r['end_depth_mm'],
                r['measured_turn_deg'],r['ring_deg'],*r['hand_N'],*r['hand100_N'],r['stop_end_N'])],
                len(r['safety']),r['later_protection'],r['pulse_packets'],
                *[int(r[q]) if r[q] is not None else None for q in ('pulse_complete','release_in_branch','free3s_in_branch')],r['origin'],r['program']['bundle'],r['experiment'],*r['contact_sum_N'],*r['contact_point_N'],
                int(r['physical_hold3']),r['fixture_steps'],r['wire_rows'],r['veto'],*r['segment_plug_fixture_peak_N']])
if __name__=='__main__':assert __debug__;run()
