"""Compare the new torque measurement at a recorded grip. One shared
calibration, unchanged evaluation, probes and plant. No scored restarts."""
from 支点 import *
from 同参核查 import procedure
from 保护回读 import sample
from 指令与驱动 import raw
from 运动测矩 import restored
from 同握估计 import policy
import 短段,末段预选,短段核对,同批检查,回读测功,观测重算
from 末段判读 import receipt
import numpy as np
def travel_inputs(data,center):
    assert data.shape[1]==14
    return data[:,3]-center,restored(data,center)['peak']
measure=procedure(回读测功.observe,inputs=travel_inputs)
select=procedure(末段预选.select,policy=policy)
def samples(u):
    root=u/'统一闭环/来源'
    def load(f,width):
        if f.is_file():return raw(f,width)
        name,key=f.relative_to(root).as_posix().split('/',1)
        path=('监测/'if key=='2.f64'else'主试/')+key
        h=read(root/name/'observers.json')[key]
        index=u/'V10/冷存'/name/'索引.json'
        assert read(index)[path]['sha']==h
        return sample(f,index,path,width)
    return load
def review(u,name,label):
    f=procedure(短段核对.assess,raw=samples(u),observe=measure if name!="handoff"else 回读测功.observe)
    f(u,name,label)
    doc=read(OUT/'短段核对'/name/(label+'.json'))
    signs=read(OUT/'短段'/name/(label+'.json'))['signals']
    evidence=receipt(signs,doc['probes'])
    if evidence['permitted']:
        turn=evidence['permitted']['turn']
        pulse,=[row for row in doc['probes']['data'] if row['turn']==turn]
        if min(pulse['thread_N'],pulse['stop_N'])<=0 or pulse['hand_steps']!=0:
            raise ValueError('release in unsupported window')
    # Independently compare with the original pre-filter packets, including
    # the tare offset that is constant during this grip.
    folder=u/'统一闭环/实验'/name/label/'记录'
    y=raw(folder/'trace.csv.sensing',14);x=raw(folder/'trace.csv.ticks',29)
    assert len(x)==len(y)and np.array_equal(x[:,0],y[:,1])
    bias=x[1:,13]*.001-y[1:,3]-10.8*np.diff(y[:,3])
    assert np.ptp(bias)<1.e-9
    ledger=dict(driver=sha(Path(__file__)),reference=sha(HERE/'运动测矩.py'),source=sha(OUT/'短段核对'/name/(label+'.json')),
       base=sha(HERE/'回读测功.py'),signals=sha(folder/'trace.csv.sensing'),ticks=sha(folder/'trace.csv.ticks'),
       zero_Nm=float(bias.mean()),range_Nm=float(np.ptp(bias)),permission=evidence['permitted'])
    write(OUT/'测矩核实'/name/(label+'.json'),ledger)
def main(u,cmd,name,*rest):
    if cmd=='plan':
        goals=select(u,name)
        print('pilot stations',[(g['tag'],g['begin'],g['end'])for g in goals])
        短段.make(u,name,policy(u,name))
        return
    if cmd=='summary':
        procedure(同批检查.check_finished,select=select,assess=review)(u,name)
        return
    t,a,b=rest;start,end=int(a),int(b)
    if cmd=='run':
        assert read(OUT/'短段预选'/(name+'.json'))['controller']==read(u/'统一闭环/实验'/name/'原提案.json')
        短段.row(u,name,t,start,end)
    elif cmd=='read':
        procedure(短段.result,raw=samples(u))(u,name,t,start,end)
        review(u,name,'_'.join(rest))
    else:raise ValueError(cmd)
if __name__=='__main__':assert __debug__;main(Path(sys.argv[1]).resolve(),*sys.argv[2:])
