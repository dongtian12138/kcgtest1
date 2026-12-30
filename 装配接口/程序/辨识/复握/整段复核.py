"""Read all phases of a diagnostic from the chosen forward stroke onwards.
Finger k is HandKit Fk. Peak hand loads include simultaneous fixture loads.
Keep full-assembly grades strictly separate from local outcomes.
"""
import sys,json,math
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 同起点 import table,digest,read,sha
def window(a,ms):
    # Exact maximum over arbitrary windows of a piecewise constant trace:
    # a maximum has either its left or right edge on a sample boundary.
    den=ms*7680/1000;n=int(den);frac=den-n
    if len(a)<n+(frac>0):return None
    t=np.vstack([np.zeros((1,a.shape[1])),np.cumsum(a,axis=0,dtype=float)])
    s=t[n:]-t[:-n]
    v=np.maximum(s[:-1]+frac*a[n:],s[1:]+frac*a[:-n]) if frac else s
    return (v.max(0)/den).tolist()
def latch(folder,turn):
    matrix=lambda key,w:np.memmap(folder/key,'<f8','r').reshape(-1,w)
    y=matrix('2.f64',22);x=matrix('thread.f64',18)
    digits=np.memmap(folder/'digits.f32','<f4','r').reshape(-1,24)
    plate=np.fromfile(folder/'digits.f32.fixture','<f8').reshape(-1,18)
    stages=[a for a in table(folder/'trace.csv.forces')if int(a['index'])>=0]
    assert len(x)==len(y)==len(digits)==sum(int(a['steps'])for a in stages)
    assert np.max(abs(y[:,1]-1./7680))<1.e-12
    first=sum(int(q['steps'])for q in stages if int(q['index'])<turn)
    q=plate[(plate[:,0]>=first)&(plate[:,4]>0)]
    object_f=digits[first:,15:].astype(float).reshape(-1,3,3)[:,::-1];fixture=np.zeros_like(object_f)
    fi=q[:,0].astype(int)-first;finger=2-q[:,3].astype(int)
    np.add.at(fixture,(fi,finger),q[:,15:18])
    net=np.linalg.norm(object_f+fixture,axis=2)
    assert np.max(abs(np.linalg.norm(object_f,axis=2)-y[first:,[19,13,7]]))<1.e-5
    normal=np.zeros_like(net);np.add.at(normal,(fi,finger),q[:,4])
    assert np.max(abs(normal-y[first:,[21,15,9]]))<1.e-8
    data=y[first:];p=x[first:]
    touch=np.any(data[:,[4,10,16,9,15,21]]>0.,axis=1)
    end=int(np.nonzero(touch)[0][-1]+1)if np.any(touch)else 0
    seat=np.flatnonzero(p[:,10]>0)
    f=np.argmax(net,axis=0)
    motion=[];start=0
    for r in stages:
        if int(r['index'])<turn:continue
        n=int(r['steps']);stop=start+n
        u=p[start:stop];k=data[start:stop]
        q0=dict(index=int(r['index']),kind=int(r['act']),start=start,count=n,peak_N=net[start:stop].max(0).tolist(),
              max_shell_N=normal[start:stop].max(0).tolist(),depth_mm=float(r['depth1']),feed_mm=float(r['depth1'])-float(r['depth0']),
              sleeve_deg=math.degrees(float(r['spin1'])-float(r['spin0'])),stop_max_N=float(u[:,10].max()),
              ring_3=int(np.sum(np.all(k[:,[17,11,5]]>0.,axis=1))),
              torque_100ms_Nm=window(k[:,[20,14,8]].sum(1).reshape(-1,1)*.001,100))
        assert abs(q0['stop_max_N']-float(r['max_stop']))<1.e-6
        motion.append(q0);start=stop
    assert start==len(net)
    w=p[end:]
    def limits(i):return [float(w[:,i].min()),float(w[:,i].max())]if len(w)else None
    info=dict(total_steps=len(x),since_turn=len(p),turn=turn,turn_local_start=first,start_depth_mm=float(p[0,16]),
       peak_finger_F123_N=net.max(0).tolist(),peak_phase_F123=[next(r['index']for r in motion if r['start']<=j<r['start']+r['count'])for j in f],
       mean_peak={str(t):window(net,t)for t in (1,10,100)},
       flange_peak_N=normal.max(0).tolist(),flange_steps=int(np.sum(np.any(normal>0,axis=1))),
       cable_contact_bytes=(folder/'cable_hand.f64').stat().st_size,
       first_stop_step=int(seat[0])if len(seat)else None,peak_stop_N=float(p[:,10].max()),
       last_touch_plus_one=end,after_release_steps=len(w),after_release_seconds=len(w)/7680.,
       after_release_thread_N=limits(9),after_release_stop_N=limits(10),after_release_depth_mm=limits(16),
       after_release_pin_count=limits(13),after_release_seal_N=limits(14),stages=motion)
    info['sustained_contact_observation']=bool(end and len(w)>=3*7680 and np.all(w[:,9]>0)and np.all(w[:,10]>0))
    return info
def record(p,tag,label,dst):
    assert not read(p/'run.json')['warnings']
    plan=read(p.parent/'plan.json')
    turn=plan['at']+15;signals=latch(p,turn)
    votes=table(p/'trace.csv.qualification')
    trigger=[q for q in table(p/'trace.csv.events')if int(q['index'])>=turn and int(q['event'])>0]
    manifest={k:sha(p/k)for k in ['2.f64','digits.f32','digits.f32.fixture','thread.f64','trace.csv.poses','trace.csv.forces','trace.csv.guard','trace.csv.sensing','trace.csv.events','trace.csv.qualification','trace.csv.reserve','trace.csv.mesh','bearing.f64','run.json']}
    signed=dict(case=tag,mode=label,scored=False,origin=plan['manifest'],source=plan['model'],controller=plan['patched'],
        prior_code=plan['source'],build=sha(p.parent/'plan.json'),program=sha(Path(__file__)),signals=manifest,
        local_decision=read(p/'run.json')['decision'],initial_regrasp=turn,measurements=signals,alarm=trigger,votes=votes,proof=table(p/'trace.csv.reserve'))
    for extra in ['paired.json','matched.json','policy.json']:
        if (p/extra).is_file():signed[extra]=read(p/extra)
    dest=dst/'整段';dest.mkdir(exist_ok=True,parents=True)
    (dest/(tag+'_'+label+'.json')).write_text(json.dumps(signed,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    print(tag,label,signals['sustained_contact_observation'],len(trigger),np.round(signals['peak_finger_F123_N'],2),round(signals['after_release_seconds'],4),flush=True)
def collect(d,dst):
    # Each variant has a separate output directory, never concatenated.
    for tag in ('C_L01','A_L05','TE_L09','B_L05'):
        for cat,modes in [('原短',['repeat','offset']),('测高',['repeat','lower']),('握位',['lower5','rib5','shoulder5']),
            ('行程',['effort']),('定力',['steady']),('连续',['sequence']),('顺转',['compliant']),('soft',['soft']),('cruise',['cruise']),('低载',['light']),('未许可复验',['shoulder5'])]:
            for name in modes:
                root=(d if cat=='原短'else d/cat)/tag/name
                if not(root/'run.json').is_file():continue
                out=dst/'整段'/(tag+'_'+name+'.json')
                if out.exists()and read(out)['program']==sha(Path(__file__)):
                    assert read(out)['signals']['run.json']==sha(root/'run.json');continue
                record(root,tag,name,dst)
if __name__=='__main__':
    assert __debug__;collect(*map(Path,sys.argv[1:3]))
