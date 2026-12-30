"""Audit the registered L terminal vote. Preserve actual branch names.
The physical state appears only after the vote has been reconstructed."""
from pathlib import Path
import argparse,math,csv,json,sys
from 整程 import sha,read
def table(f):
    with f.open()as h:return list(csv.DictReader(h))
def item(rows,key,value):
    q,=[x for x in rows if int(x[key])==value]
    return q
def evaluate(lock,reserve,settled,transfer,vote):
    sf=float(lock['sigma_N']);sm=float(lock['sigma_Nm'])
    theta=float(reserve['arm_roll_deg']);energy=float(reserve['net_work_J'])
    F=float(reserve['braked_N']);M=float(reserve['braked_Nm'])
    peak=float(settled['loaded_Nm']);drive=float(reserve['drive_Nm'])
    assert F>3.*sf
    q=-1000.*M/F
    uncertainty=3.*(1000.*sm+abs(q)*sf)/(F-3.*sf)
    assert abs(q-float(reserve['lever_mm']))<1.e-6 and abs(uncertainty-float(reserve['spread_mm']))<1.e-6
    tan=.00762/(2*math.pi*.020);mu=.45
    back=.020*(mu-tan)/(1.+mu*tan)
    forward=.020*(mu+tan)/(1.-mu*tan)
    limit=(max(0.,theta)+.2)*math.pi/180.
    early=bool(int(vote['early']))
    def above(n):
        return early and min(peak,drive)>n+3.*sm and energy>(n+3.*sm)*limit
    lever=q-uncertainty-1000.*back
    assert (lever>0.)==bool(int(reserve['positive']))==bool(int(settled['positive']))
    work=above(.55);hard=above(.50)
    assert work==bool(int(vote['above_work']))and hard==bool(int(vote['beyond_detent']))
    brake=q-uncertainty-1000.*forward
    margin=float(transfer['light_Nm'])-3.*sm-forward*(abs(float(transfer['light_N']))+3.*sf)
    valid=bool(int(vote['condition']));robust=bool(int(vote['eligible']))
    nominal=q>1000.*back
    prior=bool(int(vote['prior']))
    assisted=valid and robust and lever>0. and not hard and brake<=0. and margin<=0.
    asserted=bool(int(vote['pressure_test']))
    evidence=bool(int(vote['observed_decrease']))
    path=work and (prior or nominal)
    ok=valid and robust and not assisted and (not asserted or evidence)and (lever>0. or path)
    assert bool(int(vote['ambiguous']))==assisted and bool(int(vote['current']))==ok
    assert bool(int(settled['accepted']))==ok
    return dict(turn=int(vote['turn']),decision_action=int(settled['index']),step=int(vote['step']),
      eligible=robust,common_valid=valid,early=early,prior=prior,extra_stationary_blocks=int(vote['settle_blocks']),
      reduced_target=bool(int(vote['reduce_support'])),requested_retest=bool(int(vote['request_support'])),
      measured_difference_when_challenged_N=float(vote['delta_load_N'])if asserted else None,
      support_retest=asserted,actual_decrease=evidence,sigma_N=sf,sigma_Nm=sm,braked_N=F,braked_Nm=M,
      roll_deg=theta,measured_work_J=energy,comparison_work_J=(.55+3.*sm)*limit,drive_Nm=drive,strong_Nm=peak,
      lever_mm=q,uncertainty_mm=uncertainty,above_reference_mm=lever,brake_vs_forward_mm=brake,
      load_drop_N=float(transfer['drop_N']),light_N=float(transfer['light_N']),light_Nm=float(transfer['light_Nm']),
      transfer_margin_Nm=margin,transfer_evidence=bool(int(transfer['evidence'])),transfer_available=F>3.+3.*sf,
      beyond_detent=hard,ambiguous=assisted,lever_branch=lever>0.,high_work=work,work_branch=path,approved=ok)
def audit(r,name,code):
    receipt=read(r/'manifest.json');verify=read(r/'result.json')
    assert receipt['result.json']==sha(r/'result.json')
    observations={};inputs={}
    for k in ['lock','reserve','preload','qualification','transfer_state']:
        path='finish/trajectory.csv.'+k
        assert sha(r/path)==receipt[path]
        inputs[k]=receipt[path];observations[k]=table(r/path)
    rows=[];coverage=[]
    for vote in observations['qualification']:
        rec=dict(turn=int(vote['turn']),original_approved=bool(int(vote['current'])),reason='reconstructed')
        coverage.append(rec)
        turn=int(vote['turn'])
        if not any(int(v['turn'])==turn for v in observations['reserve']):
            rec['reason']='no probe';continue
        reserve=item(observations['reserve'],'turn',turn)
        if reserve['valid']!='1':rec['reason']='invalid probe';continue
        if not any(int(v['turn'])==turn for v in observations['preload']):
            rec['reason']='no opening window';continue
        ready=item(observations['preload'],'turn',turn)
        if ready['observable']!='1':rec['reason']='unobservable';continue
        lock=item(observations['lock'],'index',turn)
        opts=[v for v in observations['transfer_state']if int(v['index'])==turn+3]
        if not opts:
            rec['reason']='no load transfer record'
            continue
        assert len(opts)==1
        rows.append(evaluate(lock,reserve,ready,opts[0],vote))
    positives=[x for x in rows if x['approved']]
    assert len(positives)==sum(x['original_approved']for x in coverage),name
    h=verify.get('hold')
    return dict(case=name,result=sha(r/'result.json'),manifest=sha(r/'manifest.json'),records=inputs,
        status=verify['outcome'],windows=rows,raw_votes=coverage,has_hold=bool(h),input=sha(r/'input.json'),
        seat_ever=verify.get('checks',{}).get('seat_reaction_seen'),held_max_N=h['stop_normal_sum_N'][1]if h else None,
        scope='Re-evaluation of the terminal logic from recorded vote inputs. A vote, release, and actual metal loading are separate.',approved=len(positives),controller=code,
        held_min_N=h['stop_normal_sum_N'][0]if h else None,program=sha(Path(__file__)),rescored=False)
def write(out,a):
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix('.part');tmp.write_text(json.dumps(a,allow_nan=False,ensure_ascii=False,indent=1)+'\n')
    tmp.replace(out)
def compare(l,ev,trial):
    f=l/'辨识/控制器/finish/continuous.cpp';h=sha(f)
    assert 'const bool assisted_return='in f.read_text()
    if trial:
        source=read(trial/'input.json')['source']
        assert h==source['finish/continuous.cpp']
        out=audit(trial,trial.name,h)
        write(ev/'许可路径'/(trial.name+'.json'),out)
        print(trial.name,out['approved'],[(x['turn'],x['lever_branch'],x['work_branch'],round(x['transfer_margin_Nm']*1000,4))for x in out['windows']])
    else:
        data=[]
        for b in sorted((l/'辨识/运行').glob('*/*/*')):
            if not(b/'result.json').exists()or read(b/'result.json')['outcome']!='SEATED_AND_LOADED':continue
            label='/'.join(b.parts[-3:])
            data.append(audit(b,label,h))
        assert len(data)==32 and all(q['approved']==1 and q['held_min_N']>0. for q in data)
        results=[z for q in data for z in q['windows']if z['approved']]
        counts={k:sum((r['lever_branch'],r['work_branch'])==v for r in results)
          for k,v in [('lever_only',(True,False)),('work_only',(False,True)),('both',(True,True))]}
        assert sum(counts.values())==32
        write(ev/'许可路径'/'M2对照.json',dict(approved_routes=counts,examples=data))
        print('original 32',counts)
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires checks')
    a=argparse.ArgumentParser()
    a.add_argument('project',type=Path);a.add_argument('dest',type=Path);a.add_argument('trial',nargs='?',type=Path)
    p=a.parse_args();compare(p.project,p.dest,p.trial)
