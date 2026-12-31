"""Read the normal and friction contributions in one common 100 ms
window. These are actual moments on the rotating ring in simulation.
They are never used in the controller's own withdrawal permission."""
from 支点 import *
from 指令与驱动 import raw
from 受力全窗 import HZ
import numpy as np

def calculate(root,meter,turn,elapsed,first,last):
    p=first+elapsed;q=last+elapsed
    rec=raw(meter/'2.f64',22)[first:last]
    angles=raw(root/'digits.f32.split',24,4)[p:q].reshape(-1,3,8)[:,::-1]
    qvel=raw(root/'digits.f32.contact',30,4)[p:q,:27].reshape(-1,3,9)[:,::-1]
    digits=raw(root/'digits.f32',24,4)[p:q]
    n=HZ//10
    assert len(rec)==len(angles)==len(digits)==len(qvel) and len(rec)>=n
    normal=-angles[:,:,2].astype(float);friction=-angles[:,:,3].astype(float)
    load=.001*rec[:,[20,14,8]]
    error=float(np.max(abs(normal+friction-load)))
    assert error<2e-6
    total=load.sum(1)
    sums=np.cumsum(np.r_[0.,total])
    average=(sums[n:]-sums[:-n])/n
    i=int(np.argmax(average));sl=slice(i,i+n)
    norm=rec[sl][:,[16,10,4]];ring=rec[sl][:,[17,11,5]]
    vec=rec[sl][:,[19,13,7]];sole=(ring==norm)&(norm>0)
    speed=np.divide(qvel[sl,:,7].astype(float),ring,out=np.zeros_like(ring),where=sole)
    eq=load[sl].mean(0);a=normal[sl].mean(0);b=friction[sl].mean(0)
    assert abs(float(eq.sum())-average[i])<1.e-8
    assert abs(float(a.sum()+b.sum())-average[i])<2.e-6
    return dict(turn=turn,start=first+i,stop=first+i+n,first_t=float(rec[i,0])-1./HZ,end_t=float(rec[i+n-1,0]),
        interval_ms=100,samples=n,moment_Nm=float(eq.sum()),from_normal_Nm=float(a.sum()),
        from_friction_Nm=float(b.sum()),contribution_Nm=eq.tolist(),normal_Nm=a.tolist(),friction_Nm=b.tolist(),
        max_closure_Nm=error,force_mean_N=vec.mean(0).tolist(),force_peak_N=vec.max(0).tolist(),
        ring_normal_mean_N=ring.mean(0).tolist(),peak_positive_drive_Nm=digits[sl,3:6][:,::-1].max(0).tolist(),
        drive_ceiling_steps=(digits[sl,3:6][:,::-1]==np.float32(3.888)).sum(0).tolist(),
        sole_ring_steps=sole.sum(0).tolist(),integrated_tangential_speed_mm=(speed.sum(0)/HZ).tolist())
def main(u,v,t):
    g=BASE.parent/v/'地面';k=t+'.json';obj=read(g/'整程'/k)
    point=read(g/'受力全窗'/k);first=point['early_steps']
    a=u/v/'新策略/联试整程/整程'/t;m=a.with_name(t+'-meter')
    manifest=read(a/'manifest.json')
    keys=['digits.f32','digits.f32.contact','digits.f32.split','finish/trajectory.csv.forces']
    assert all(manifest[h]==sha(a/h)for h in keys)
    assert sha(m/'summary.json')==point['meters']
    assert sha(m/'2.f64')==read(m/'summary.json')['stages']['finish']['file_sha256']
    phases=table(a/'finish/trajectory.csv.forces')
    seq={};clock=0
    for r in phases:
        j=int(r['index'])
        if j<0:continue
        n=int(r['steps']);seq[j]=(clock,clock+n,int(r['act']));clock+=n
    assert clock==point['late_steps']
    windows=[]
    for z in obj['regrasp']:
        j=int(z['turn']);e=int(z['open'])
        if float(next(q['command_deg']for q in table(a/'finish/trajectory.csv.policy')if int(q['index'])==j and q['record']=='turn'))<=0:continue
        ix=seq[j][0];end=seq[e][0]
        assert seq[j][2]==6 and seq[e][2]==3
        h=calculate(a,m,j,first,ix,end)
        h.update(approved=z['release']=='1',action_at_center=next(key for key,(l,r,_)in seq.items()if l<=(h['start']+h['stop'])//2<r))
        windows.append(h)
    write(g/'同窗传矩'/k,dict(program=sha(Path(__file__)),source=sha(g/'整程'/k),trial=point['trial'],trace=point['meters'],
        scope='Per positive grasp, 100 ms peak of simultaneous summed moment, from start of main stroke to start of opening. Slip distance integrates normal-weighted tangential speed only while exclusively carrying on the ring. Not a circumferential displacement.',windows=windows))
    print(t,'moments',[(w['turn'],round(w['moment_Nm'],3),round(w['from_normal_Nm'],3),round(w['from_friction_Nm'],3))for w in windows if w['approved']])
if __name__=='__main__':assert __debug__;main(Path(sys.argv[1]).resolve(),*sys.argv[2:4])
