"""Verify promotion of a single controller and independently read the
complete ungraded interval following each cleared regrasp. Full-trial
eligibility and extended holds are intentionally outside this analysis."""
from 进度 import *
from 试段 import control
from 持握 import change_pinch
from 起扣复现 import pilot
from 控制身份 import identity,registered
from 起点与独立整程 import controller_difference
from 握压段比较 import metrics
import difflib

def audit(v,b):
    x=spec(v);old=spec(b);mode=x['mode']
    assert mode=='survey_transfer' and x['promoted']['parent']==b
    base=cmodel(b);candidate=cmodel(v)
    key='control/load_guard.hpp';original=(base/key).read_text()
    prior=(base/'finish/continuous.cpp').read_text()
    driver=(candidate/'finish/continuous.cpp').read_text()
    header=(candidate/key).read_text()
    assert header==change_pinch(mode,original) and driver==control(b,mode)
    for needle in ('trial.id','trial.supply','trial.scene','C_L','C_H','J35_LAST_SLICE','J35_SLICE','F_ORBIT_LEDGER'):
        assert needle not in driver+header
    assert header.count('reset>0.')==1 and driver.count('reg.reset')==2
    assert 'reg.reset' not in prior and 'retrying&&std::abs(height-last_rim)<=.35' in header
    arm1=header[header.index('    bool reconfigure('):header.index('                const double F=std::clamp(e.axial_sum')]
    arm2=original[original.index('    bool reconfigure('):original.index('                const double F=std::clamp(e.axial_sum')]
    assert arm1==arm2
    # Nothing following acquisition of pressure or pre-test readiness
    # is used to redefine closing evidence, visual checks or a release.
    assert driver[driver.index('            release.station=j;'):]==prior[prior.index('            release.station=j;'):]
    invariant=['finish/evaluate.py','finish/plant.hpp','finish/transmission.hpp','physics/coupling.hpp',
               'data/grasp.xml','control/wrench.hpp','physics/rod.hpp','finish/光学接口.py','finish/socket.bin']
    same={k:x['assembly'][k]for k in invariant}
    assert all(old['assembly'][k]==q for k,q in same.items())
    assert x['baseline']==old['baseline'] and x['reference']==old['reference'] and x['settings']==old['settings']
    assert x['pressure_solver']['assembled']==old['pressure_solver']['assembled']
    h=.5*1.84*math.pi/180.;beta=math.atan2(.355-24.*(1.-math.cos(h)),24.*math.sin(h))
    radius=23.6;mu=.45;hold=.55/(.003*mu*radius)
    threshold=.003*radius*hold*math.tan(beta)
    result=[]
    for t in ['C_H01','C_H03']:
        start=O/b/'重握位置/fresh_rim'/(t+'.json')
        case=read(start);assert case['t']==t and not case['scored']
        path=Path('同抓/fresh_rim')/mode/(t+'_208_228')
        d=D/b/path/'记录';r=(O/b/path).with_suffix('.json')
        z=read(r);reg=read(d.parent/'登记.json')
        assert z['entry']==reg and not z['scored'] and not reg['scored']
        assert identity(b,reg['program'])==registered(v)
        assert not controller_difference(x,old['assembly'],reg['program'])
        assert z['receipt']==sha(d/'receipt.json') and read(d/'receipt.json')['registration']==sha(d.parent/'登记.json')
        assert reg['signals']['finish/trajectory.csv.at_208']==sha(D/b/'试段/fresh_rim'/(t+'_193_213')/'记录/trace.csv.at_208')
        a=pilot(b,d/'2.f64',22);table=pilot(b,d/'thread.f64',18);q=pilot(b,d/'trace.csv.guard',78)
        rows=lines(d/'trace.csv.forces');signals=metrics(a,table,rows)
        assert len(a)==z['steps']==len(table)
        assert np.allclose(signals['peak_N'],z['peak'],rtol=0,atol=1.e-10)
        chosen=[r for r in z['transfer'] if int(r['current'])==1]
        assert len(chosen)==1 and z['open'] and z['held3']
        grip=chosen[0]
        reserve_J=float(grip['actual_work_J'])-float(grip['required_J'])
        assert reserve_J>0 and int(grip['above_work'])==1
        pressure={'first':int(z['transfer'][0]['turn']),'second':int(grip['turn'])}
        command={};force={}
        for label,j in pressure.items():
            mask=q[:,1]==j;w=q[mask]
            assert len(w)>120
            command[label]=float(w[120,77])
            item=next(s for s in z['transfer'] if int(s['turn'])==j)
            force[label]=float(item['approach_peak_Nm'])
        lock=lines(d/'trace.csv.lock')
        first=next(row for row in lock if int(row['index'])==pressure['first'])
        sigma=float(first['sigma_Nm']);reserve=force['first']-3.*sigma-threshold
        assert (reserve>=0.)==(command['second']<hold-.5)
        assert abs(command['first']-hold)<.1
        audit=O/b/'分段余量'/('-'.join(path.parts)+'.json')
        status=read(audit);assert status['trace']==sha(r) and status['lower_mm']>0.
        assert signals['fixture_steps']==0 and not z['alerts']
        H=signals['hold'];assert H['samples']==23040 and H['tooth_N']>0 and H['stop_N']>0 and H['seal_N']>0
        assert H['pairs_min']==128 and H['contact_steps']==0
        result.append(dict(t=t,primary=sha(start),case_file=r.relative_to(O).as_posix(),measurement=sha(r),
           input=reg['signals']['finish/trajectory.csv.at_208'],clock=hashlib.sha256(q.tobytes()).hexdigest(),
           observer=sha(audit),distal_lower_mm=status['lower_mm'],pressure_reference_at_packet_121_N=command,
           peak_50ms_wrist_Nm=force,sigma_Nm=sigma,recovery_margin_Nm=reserve,nominal_on_next_turn=reserve>=0.,
           loaded_test_margin_J=reserve_J,record=signals))
        print(t,round(reserve,5),np.round(list(command.values()),3),np.round(signals['peak_N'],3),round(H['stop_N'],6))
    delta=O/v/('相对'+b+'握压.diff')
    delta.write_text(''.join(difflib.unified_diff(original.splitlines(True),header.splitlines(True),b+'/'+key,v+'/'+key,n=3)))
    write(O/v/'复位切换.json',dict(v=v,previous=b,pilot_only=True,scored=False,from_tray=False,
         reader=sha(Path(__file__)),identity=registered(v),controller=x['root'],header_change=sha(delta),
         control_hash=x['assembly']['finish/continuous.cpp'],identical_safety_block=hashlib.sha256(arm1.encode()).hexdigest(),
         mechanical_and_assessment=same,nominal_radius_mm=radius,mu=mu,holding_N=hold,flank_deg=math.degrees(beta),
         pressure_crossing_Nm=threshold,conditions=result))
if __name__=='__main__':assert __debug__;audit(*sys.argv[1:])
