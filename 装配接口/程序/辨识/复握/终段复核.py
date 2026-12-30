"""Independent audit of non-scored regrasp episodes. No motion is executed.
Retain both votes. Identify first metal load from simulator observations only
afterwards and reconstruct the complete last 3 seconds from saved poses."""
import json,sys,math,csv
from pathlib import Path
import numpy as np
from 整段复核 import table,latch,sha,read,digest,window
from 止口复算 import assess
from 核验估角 import swing
import mujoco as mj
here=Path(__file__).resolve().parent
def sequence(p):
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
def audit_motion(folder,first,r,stages,live):
    # Same timestamps for encoder, image and post-hoc body rotation.
    path=folder/'camera/phase.jsonl'
    if not path.is_file():return None
    frames=sequence(path)
    pose=np.memmap(folder/'trace.csv.poses','<f8','r').reshape(-1,31)
    m=mj.MjModel.from_binary_path(str(live/'start/live.mjb'));d=mj.MjData(m)
    with np.load(live/'start/carry.npz')as a:mj.mj_setState(m,d,a['live'],mj.mjtState.mjSTATE_INTEGRATION)
    def axes(i):
        d.qpos[:]=pose[i,1:];mj.mj_kinematics(m,d)
        frame=lambda k:d.body(k).xmat.reshape(3,3)
        h,n,s=map(frame,('frozen_hand','ring','socket'))
        return s.T@n,s.T@h,h.T@n
    idx=lambda t:int(np.searchsorted(pose[:,0],t-1.e-8))
    prev={};runs={};est=[]
    for f in frames:
        stamp=f.get('stamp',f.get('clock'));i=idx(stamp)
        assert abs(pose[i,0]-stamp)<1.e-7
        a=axes(i);op=int(f.get('operation',first))
        if op not in runs:runs[op]=np.zeros(3)
        if op in prev:runs[op]+=np.array([swing(z,w)for z,w in zip(prev[op],a)])
        prev[op]=a
        q=dict(source=f,step=i,nut_deg=runs[op][0],palm_deg=runs[op][1],slip_deg=-runs[op][2])
        if 'frame'in f:q['image']=sha(folder/'camera'/('wrist_'+str(f['frame'])+'.npz'))
        if 'loss_deg'in f:q['loss_error_deg']=float(f['loss_deg']-q['slip_deg'])
        est.append(q)
    if (folder/'trace.csv.reset').is_file():
        assert len(frames)==2
        a,b=frames;step=next(k for k in stages if int(k['index'])==first+8)
        assert a['clock']<b['clock']<float(step['t0']) and len(table(folder/'trace.csv.reset'))==1
        reset=table(folder/'trace.csv.reset')[0]
        assert float(reset['inward_deg'])+17.5<=float(reset['span_deg'])+1.e-7
        assert int(reset['initial'])==a['code'] and int(reset['open'])==b['code']
        # Phase modulo 45 degrees only. Two frames do not resolve unwrapped motion.
        q['residual_mod45_deg']=float((b['angle']-a['angle']-q['nut_deg']+22.5)%45.-22.5)
    else:reset=None
    return dict(frames=est,source=sha(path),reset=reset,
                max_compute_s=max(v['compute_s']for v in frames),
                brakes=[v for v in frames if v.get('brake')])
def check(z,trial,folder,tag,out,optics):
    h=read(folder/'receipt.json');run=read(folder/'run.json')
    assert not run['warnings'] and not h['scored'] and h['case']==trial.name
    assert h['source']==sha(trial/'manifest.json') and sha(trial/'start/live.mjb')==read(trial/'manifest.json')['start/live.mjb']
    ref=read(out/'同起点/参照'/(trial.name+'.json'));at=int(h['station'])
    assert at==ref['at'] and sha(trial/f'finish/trajectory.csv.at_{at}')==ref['station']
    raw=table(folder/'trace.csv.qualification');votes=table(folder/'trace.csv.regrasp')
    st=table(folder/'trace.csv.forces');pol=table(folder/'trace.csv.policy')
    assert int(st[0]['index'])==at and len(raw)==len(votes)
    for t,q in zip(votes,raw):assert t['original']==q['current'] and t['turn']==q['turn']
    assert all(int(v['release'])==0 for v in votes if not int(v['repeat']))
    match={}
    # A phase reset after the first vote must preserve all seven raw streams
    # until that vote. In-motion use of the brake can diverge at the first
    # reaction to the delayed observation. Count that exact common prefix.
    earliest=ref['steps']
    for k,t in ref['streams'].items():
        n=t['rows'];got=digest(folder/k,0,n,t['cols'])
        if got==t['hash']:match[k]=dict(shared=n,hash=got)
        else:
            old=folder if tag=='active' else z/'新策略/终检版/片段'/trial.name
            assert old!=folder and digest(old/k,0,n,t['cols'])==t['hash'],k
            load=lambda p:np.memmap(p/k,'<u8','r').reshape(-1,t['cols'])[:n]
            a=load(old);b=load(folder);u=min(len(a),len(b))
            j=np.nonzero(np.any(a[:u]!=b[:u],axis=1))[0]
            lead=int(j[0])if len(j)else u
            match[k]=dict(shared=lead,hash=digest(folder/k,0,lead,t['cols']))
            if t['stride']==1:earliest=min(earliest,lead)
    if tag!='brake':
        assert raw[0]==ref['expected']
        assert all(v['shared']==ref['streams'][k]['rows']for k,v in match.items())
    sig=latch(folder,at)
    rep=latch(folder,at+15) if any(int(v['index'])==at+15 for v in st)else None
    hand=list(csv.DictReader((folder/'trace.csv').open()))
    trace=[q for q in hand if int(q['index'])==277]
    travel=float(trace[-1]['hand_z'])-float(trace[0]['hand_z']) if trace else None
    open_rows=[q for q in hand if int(q['index'])==int(votes[-1]['open'])]
    net_travel=float(hand[-1]['hand_z'])-float(open_rows[0]['hand_z']) if trace else None
    records=table(folder/'trace.csv.events')
    alarms=[v for v in records if int(v['event'])>0]
    shots=audit_motion(folder,at,run,st,trial)
    if shots and shots['brakes']:
        stamps=[row for row in shots['frames'] if row['source'].get('brake')]
        assert earliest>=stamps[0]['step']+1920
    optics_report=read(optics)
    assert optics_report['driver_log']==sha(folder/'camera/optics.jsonl')
    assert optics_report['decision']==votes[-1] and int(votes[-1]['views'])==int(optics_report['compatible'])
    decision=any(int(v['release'])for v in votes)
    final=next((v for v in st if int(v['index'])==-1),None)
    hold=None
    if final:
        assert int(final['steps'])==23040 and int(st[-2]['index'])==278 and decision
        hold=assess(trial,folder)
        assert abs(hold['min_stop_N']-float(final['min_stop']))<1.e-6
        assert abs(hold['min_thread_N']-float(final['min_thread']))<1.e-6
    observation=bool(hold and hold['observation']and sig['sustained_contact_observation']and travel and travel>0)
    turns=[{k:v[k]for k in ('index','wrist_deg','command_deg','est_turn_deg','axial_mm')}for v in pol if v['record']=='turn']
    data=dict(case=trial.name,variant=tag,fresh_start=False,scored=False,registration=h,run=run,commands=turns,
        original=raw,regrasp=votes,alarms=alarms,proof=table(folder/'trace.csv.reserve'),datum=table(folder/'trace.csv.datum'),
        same_reference=sha(out/'同起点/参照'/(trial.name+'.json')),common=match,common_high_rate=earliest,
        optics=sha(optics),views=optics_report['compatible'],orientation=shots,
        terminal=sig,second=rep,withdrawal_z_mm=travel,release_to_end_z_mm=net_travel,release_permitted=decision,hold=hold,
        held_after_retreat=observation,final_record=final,
        source={n:sha(folder/n)for n in ['run.json','receipt.json','2.f64','digits.f32','digits.f32.fixture',
            'cable_hand.f64','thread.f64','bearing.f64','pressure.f64','motion.csv','trace.csv']+
            ['trace.csv.'+u for u in ('poses','events','forces','policy','guard','qualification','reserve','regrasp','datum')]},
        software={q:sha(here/q)for q in ['终段复核.py','整段复核.py','止口复算.py','核验估角.py']})
    dst=out/'终检';dst.mkdir(exist_ok=True)
    (dst/(trial.name+'_'+tag+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
    print(trial.name,tag,earliest,decision,observation,travel,len(alarms),[round(x,3)for x in sig['peak_finger_F123_N']],hold and hold['min_stop_N'],flush=True)
if __name__=='__main__':
    assert __debug__
    z,out=map(Path,sys.argv[1:3]);e=z/'新策略/终检版'
    for tag,sub,m in [('active','片段',''),('shift','对照','对照'),('brake','限转/A','限转/A'),('phase','复位/TE','复位/TE'),('rear','后缘/TE','后缘/TE')]:
        for p in sorted((e/sub).glob('*_L*')):
            if len(sys.argv)>3 and tag not in sys.argv[3:]:continue
            if not(p/'receipt.json').exists():continue
            check(z,z/'记录'/p.name,p,tag,out,out/'光学'/m/(p.name+'_active.json'))
