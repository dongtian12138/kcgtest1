"""Single intervention at the identical wrist state, never a whole trial."""
import sys,hashlib,math
from pathlib import Path
import numpy as np
from 比对实参 import read,write,report,sha
from 指令与驱动 import raw,table
from 同握验算 import digest,window
def check(U,v,tag,at):
    dst=report/v/'减速对照';name=tag+'_'+str(at);file=dst/(name+'_登记.json');d=read(file)
    root=U/'减速诊断'/v/tag/str(at);t=U/v/'新策略/联试整程/整程'/tag
    assert d['metadata']==sha(Path(__file__).with_name('减速前馈.py')) and d['condition']==sha(t/'input.json')
    assert all(sha(t/n)==h for n,h in d['source_files'].items())
    rows=table(t/'finish/trajectory.csv.forces');start=sum(int(x['steps'])for x in rows if 0<=int(x['index'])<at)
    end=sum(int(x['steps'])for x in rows if 0<=int(x['index'])<at+2)
    head=round(float(rows[0]['t0'])*1920);source=root/'original/记录'
    common={};delta={};stats={}
    for key,n0,w,stride in [('thread.f64','finish/m2_steps.f64',18,1),('trace.csv.poses','finish/trajectory.csv.poses',31,1),
        ('trace.csv.guard','finish/trajectory.csv.guard',78,32),('trace.csv.mesh','finish/trajectory.csv.mesh',4,1),('trace.csv.sensing','finish/trajectory.csv.sensing',14,32),
        ('pressure.f64','pressure.f64',12,1),('bearing.f64','bearing.f64',9,1),('2.f64','2.f64',22,1)]:
        folder=t if '/' in n0 else t.with_name(tag+'-meter');prefix=head if key=='bearing.f64'else 0
        orig=raw(folder/n0,w)[prefix+start//stride:prefix+end//stride];a=raw(source/key,w);b=raw(root/'lead/记录'/key,w)
        assert len(orig)==len(a)and digest(a)==digest(orig),(key,len(a),len(orig))
        common[key]=dict(n=len(a),sha=digest(a))
        n=min(len(a),len(b));i=np.flatnonzero(np.any(a[:n].view('<u8')!=b[:n].view('<u8'),axis=1))
        delta[key]=int(i[0]) if len(i)else n
    for method in ['original','lead']:
        f=root/method/'记录';assert not read(f/'run.json')['warnings']
        x=raw(f/'thread.f64',18);y=raw(f/'2.f64',22);q=raw(f/'trace.csv.guard',78)
        logs=table(f/'trace.csv.forces')
        assert [int(a['index'])for a in logs]==[at,at+1]and len(x)==len(y)==sum(int(z['steps'])for z in logs)
        assert (x[:,13]==0).all()and not table(f/'trace.csv.regrasp')
        z=y[:,[19,13,7]];k,h=map(int,np.unravel_index(z.argmax(),z.shape))
        contact=np.flatnonzero(x[:,10]>0);gate=np.flatnonzero(q[:,71]>0)
        first=int(contact[0]) if len(contact)else None
        trigger=int(q[gate[0],0])-start-1 if len(gate)else None
        main=int(logs[0]['steps']);assert len(x)-main==1920
        stats[method]=dict(steps=len(x),duration_s=len(x)/7680,first_seat_step=first,alarm_step=trigger,peak_step=k,peak_finger=h+1,
          peak_N=z.max(0).tolist(),at_peak_N=z[k].tolist(),window100ms_N=window(z),max_risk_N=q[:,58:61][:,::-1].max(0).tolist(),
          above30_s=float(np.count_nonzero(z.max(1)>30.)/7680),fixed_steps=int(np.any(y[:,[21,15,9]]>0.,axis=1).sum()),
          events=table(f/'trace.csv.events'),min_pause_stop_N=float(x[main:,10].min()),min_pause_thread_N=float(x[main:,9].min()),
          first_depth_mm=float(x[0,16]),last_depth_mm=float(x[-1,16]),spin_deg=math.degrees(float(y[-1,3]-y[0,3])),
          trace=sha(f/'2.f64'),guard=sha(f/'trace.csv.guard'),physics=sha(f/'thread.f64'))
    rec=dict(registered=sha(file),source=sha(Path(__file__)),start=start,through=end,total=end-start,common=common,
       leading_identical=delta,measured=stats,assigned_score=False,release_evaluated=False)
    write(dst/(name+'_结果.json'),rec)
    print('agreement',end-start,len(common),'changed pose',delta['trace.csv.poses'])
    for name,b in stats.items():print(name,np.round(b['peak_N'],2),np.round(b['window100ms_N'],2),b['above30_s'],b['min_pause_stop_N'],b['alarm_step'])
if __name__=='__main__':assert __debug__;check(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]))
