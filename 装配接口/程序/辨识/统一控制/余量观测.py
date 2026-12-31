"""Read both candidate and original with the same timings and channels."""
from pathlib import Path
import sys,math,numpy as np
from 比对实参 import read,write,report,sha
from 同握验算 import window,digest
from 指令与驱动 import raw,table
def results(d):
    x=raw(d/'thread.f64',18);y=raw(d/'2.f64',22);g=raw(d/'trace.csv.guard',78)
    z=table(d/'trace.csv.forces');a=int(z[0]['steps'])
    assert len(x)==len(y)==a+1920 and len(z)==2 and not read(d/'run.json')['warnings']
    assert not table(d/'trace.csv.regrasp') and not np.any(x[:,13])
    t=table(d/'trace.csv');turn=[r for r in t if r['act']=='6']
    hand=np.rad2deg(float(turn[0]['hand_angle'])-np.array([float(r['hand_angle'])for r in turn]))
    target=np.rad2deg(float(turn[0]['command_angle'])-np.array([float(r['command_angle'])for r in turn]))
    q=y[:,[19,13,7]];hit=np.flatnonzero(x[:,10]>0.)
    return dict(peak_N=q.max(0).tolist(),ms100_N=window(q),over30_ms=float((q.max(1)>30).sum()/7.68),
          alarm=table(d/'trace.csv.events'),positive_stop_samples=int(len(hit)),pause_stop_N=float(x[a:,10].min()),
          pause_thread_N=float(x[a:,9].min()),pause_end_mm=float(x[-1,16]),max_risk_N=g[:,58:61].max(0)[::-1].tolist(),
          flange_steps=int(np.count_nonzero(y[:,[21,15,9]].max(1)>0)),net_spin_deg=math.degrees(float(y[-1,3]-y[0,3])),
          encoder_goal_return_deg=float(target.max()-target[-1]),hand_reverse_from_peak_deg=float(hand.max()-hand[-1]),
          hand_deg=float(hand[-1]),samples=len(x),trace=sha(d/'2.f64'),pressure=sha(d/'thread.f64'),guard=sha(d/'trace.csv.guard'))
def main(U,v,tag,i):
    p=report/v/'减速对照';n=tag+'_'+str(i);base=p/(n+'_结果.json');reg=p/(n+'_余量登记.json')
    a=read(reg);prior=read(base);assert a['record']==sha(base)
    folder=U/'减速诊断'/v/tag/str(i);r=folder/'original/记录';s=folder/'lag/记录'
    original=results(r);lag=results(s)
    assert original['peak_N']==prior['measured']['original']['peak_N']and original['trace']==prior['measured']['original']['trace']
    streams={}
    for name,w in [('2.f64',22),('thread.f64',18),('pressure.f64',12),('trace.csv.poses',31),('trace.csv.guard',78)]:
        x=raw(r/name,w);y=raw(s/name,w);m=min(len(x),len(y))
        k=np.flatnonzero(np.any(x[:m].view('<u8')!=y[:m].view('<u8'),axis=1));k=int(k[0]) if len(k)else m
        assert digest(x[:k])==digest(y[:k]);streams[name]=dict(leading=k,sha=digest(x[:k]))
    observed=bool(max(lag['peak_N'])<max(original['peak_N'])and lag['over30_ms']<original['over30_ms']and min(lag['pause_stop_N'],lag['pause_thread_N'])>0 and not lag['alarm']and lag['flange_steps']==0)
    write(p/(n+'_余量结果.json'),dict(analysis=sha(Path(__file__)),registration=sha(reg),common=streams,original=original,lag=lag,local_criteria=observed,assembly=False))
    for b in [original,lag]:print(np.round(b['peak_N'],2),np.round(b['ms100_N'],2),round(b['over30_ms'],3),round(b['pause_stop_N'],2),round(b['net_spin_deg'],3),len(b['alarm']))
    print('eligible as a diagnostic only',observed)
if __name__=='__main__':assert __debug__;main(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]))
