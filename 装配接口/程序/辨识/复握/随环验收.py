"""Independent input, controller and trajectory accounting. A frame may
limit a later wrist command. A measured phase cannot prove completion."""
import sys,hashlib,json,math
from pathlib import Path
import numpy as np,mujoco as mj
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 回握复核 import exposures
from 合力核验 import evaluate,pair,series,read,sha,table
from 核验估角 import swing
def phase_audit(m,src,trial):
    shots=exposures(m,src,trial);lookup={int(q['frame']):q for q in shots}
    track=table(trial/'trace.csv.follow')
    with np.load(src/'start/carry.npz') as s:
        model=mj.MjModel.from_binary_path(str(src/'start/live.mjb'));d=mj.MjData(model)
        mj.mj_setState(model,d,s['live'],mj.mjtState.mjSTATE_INTEGRATION)
    pose=series(trial,'trace.csv.poses',31);previous=None;turns=[]
    assert track and len(lookup)==len(shots)and set(int(q['turn'])for q in track)=={133}
    first=lookup[267]['code'];theta0=lookup[267]['angle'];cost=[]
    assert first>0
    for i,r in enumerate(track):
        assert int(r['tick'])==i and first==int(r['base'])
        assert int(r['applied'])==(0 if i==0 else int(track[i-1]['pending']))
        assert i==0 or abs(float(r['time'])-float(track[i-1]['time'])-.25)<1.e-7
        frame=267 if not i else 23300+i
        q=lookup.get(frame)
        if q:
            assert q['code']==int(r['pending']) and abs(q['clock']-float(r['time']))<1.e-7
            if i>0:cost.append(q['sensor_and_fit_s'])
            n=int(np.argmin(abs(pose[:,0]-q['clock'])))
            assert abs(pose[n,0]-q['clock'])<1.e-7
            d.qpos[:]=pose[n,1:];mj.mj_kinematics(model,d)
            def basis(k):return d.body(k).xmat.reshape(3,3)
            A=basis('socket').T@basis('ring')
            B=basis('socket').T@basis('frozen_hand')
            if not i:ref=A;w=B
            true=float(swing(ref,A));palm=float(swing(w,B))
            theta=math.remainder(q['angle']-theta0,45.)if q['code'] else None
            turns.append(dict(id=frame,time=q['clock'],measured=theta,arm_command=float(r['rotation']),palm=palm,
                ring=true,slip=palm-true,error_deg=theta-true if theta is not None else None))
        else:assert int(r['pending'])==first and float(r['rotation'])==0.
        available=int(r['applied'])
        if available:
            assert float(r['delta'])==math.remainder(.5*(available-first),45.)
            assert float(r['credit'])==max(0.,3+float(r['delta']))
        else:assert float(r['credit'])==0.
        if previous is not None:
            assert float(previous['rotation'])<=float(r['rotation'])+1.e-9
            assert float(r['rotation'])<=max(float(previous['credit']),float(previous['rotation']))+1.e-9
        previous=r
    return dict(captures=shots,schedule=track,alignment=turns,nominal_delay_s=.25,max_error_deg=max(abs(y['error_deg'])for y in turns if y['error_deg']is not None),
        synthetic_warm_s=[float(np.min(cost)),float(np.median(cost)),float(np.max(cost))],warm_exceeding_period=sum(t>.25 for t in cost),
        cold_s=lookup[267]['sensor_and_fit_s'],measured_hardware_latency=False,log=sha(trial/'trace.csv.follow'))
def check(d,v):
    out=v/'合力';f=out/'随环登记.json';reg=read(f)
    assert reg['program']==sha(here/'随环驱动.py')and reg['evidence']==sha(out/'C_L01_project.json')
    tag=reg['tag'];k=reg['from_grip'];new=d/'随环驱动/C';old=d/'合力输入/project/C'
    target=new/tag;last=old/tag;src=d/'合力输入/来源'/tag;ref=d/'随环复位/C'/tag
    assert reg['control']==sha(new/'build.json')==read(target/'receipt.json')['build']
    assert reg['source']==sha(last/'receipt.json')
    assert reg['state']==sha(target/'trace.csv.at_133')==sha(ref/'trace.csv.at_133')==sha(last/'trace.csv.at_133')
    data=read(new/'build.json')['source'];before=read(old/'build.json')['source']
    assert all(sha(new/'模型'/f)==x for f,x in data.items())
    assert [k for k,x in data.items()if before[k]!=x]==['finish/continuous.cpp']
    # This intervention changes the arm command, not the squeeze law.
    # The first unequal bridge record can be a response to prior motion.
    from 同姿量测 import same
    streams=same(last,target)
    assert min(x['common']for x in streams.values()if x['width']not in (14,78))>=reg['unchanged_min_seconds']*7680
    motion=phase_audit(new/'模型',src,target)
    record=read(out/'C_L01_project.json')
    a=record['before'];b=record['after'];c=evaluate(target,k)
    assert a==evaluate(ref,k) and b==evaluate(last,k)
    def peak(y):return max(y['during']['peak_finger_F123_N'])
    assert a['before_mm']==b['before_mm']==c['before_mm']
    accepted=bool(c['retained_mm']>a['retained_mm']and peak(c)<=peak(a) and not c['alarm'] and not c['during']['flange_steps']
       and not c['during']['cable_contact_bytes']and c['gate']['release']=='0')
    doc=dict(registered=sha(f),script=sha(Path(__file__)),evaluate=sha(here/'合力核验.py'),frames=sha(here/'回握复核.py'),
            inspection=sha(here/'核验估角.py'),scored=False,exposures=motion,common=streams,
            trial=c,admissible=accepted,compared_to=sha(out/'C_L01_project.json'))
    (out/'随环驱动.json').write_text(json.dumps(doc,indent=1,allow_nan=False,ensure_ascii=False)+'\n')
    for x in (a,b,c):
        print('retained %.7f'%x['retained_mm'],'peak',np.round(x['during']['peak_finger_F123_N'],3),
          'roll',x['policy'][0]['wrist_deg'],'actual',np.round([t['ring_deg']for t in x['moments']],3),'max100',
          round(max(x['during']['mean_peak']['100']),2),'alarm',len(x['alarm']))
    print('criterion',accepted,'same',streams['2.f64']['common'],'phase err',motion['max_error_deg'],'overrun',motion['warm_exceeding_period'])
if __name__=='__main__':assert __debug__;check(*[Path(a).resolve()for a in sys.argv[1:3]])
