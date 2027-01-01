"""An actual same-state A/B analysis. Each branch starts from rest_224
and stops at its own exit, without prefixing a recorded physical success.
"""
from 进度 import *
from 接触扇区 import get
from 控制身份 import identity,registered
from 起点与独立整程 import diff
from 临界复算 import sources
from 分支复查 import audit
def branch(name,v,end):
    path='同抓/confirmed_seal+sector_load/'+name+'/C_L17_224_'+str(end)
    r=O/'P59'/(path+'.json');d=D/'P59'/path/'记录';z=read(r)
    assert not z['scored'] and read(d.parent/'登记.json')==z['entry'] and sha(d/'receipt.json')==z['receipt']
    assert read(d/'receipt.json')['registration']==sha(d.parent/'登记.json')
    assert identity('P59',z['entry']['program'])==registered(v)
    a=get('P59',d/'2.f64',22);h=get('P59',d/'thread.f64',18)
    assert len(a)==len(h)==z['steps'] and not read(d/'run.json')['warnings']
    event=lines(d/'trace.csv.transfer_state')[0]
    g=get('P59',d/'trace.csv.guard',78);tick=int(g[0,0])-round(g[0,3]*7680.)
    hit=int(event['hit'])-tick-1
    done=int(event['step'])-tick
    ledger=a[:,[19,13,7]];maximum=ledger.max(0)
    assert np.allclose(maximum,z['peak'])
    loc=int(np.argmax(ledger.max(1)));tot=0;peak_id=None
    for e in lines(d/'trace.csv.forces'):
        if int(e['index'])<0:continue
        tot+=int(e['steps'])
        if tot>loc:peak_id=int(e['index']);break
    previous=lines(d/'trace.csv.qualification')[0]
    assert previous['turn']=='223'and int(previous['challenge_n'])==600 and int(previous['above_work'])==1
    assert h[0,10]>0 and (h[:,13]==128).all()
    rec=dict(version=v,controller=registered(v),file=r.relative_to(O).as_posix(),
         starts=224,terminal=z['result'],scored=False,n=len(a),source=sha(r),
         anchor=z['entry']['signals'],peak_N=maximum.tolist(),high100_N=z['mean100'],
         at=peak_id,at_tick=loc+1,logged_force=ledger[loc].tolist(),
         later_alerts=[q for q in z['alerts']if int(q['event'])>0],
         qualification=previous,witness=event,trigger_offset=hit,stop_offset=done,
         residual_100ms_mean_N=ledger[done-768:done].mean(0).tolist(),low_pin=int(h[:,13].min()),
         minimum_seat_N=h[:,10].min(),opening=z['open'],checks=audit('P59',d,a,z))
    return rec,d
def run():
    a,u=branch('ready_load','P65',258)
    b,w=branch('rebound_lift','P66',228)
    assert a['anchor']==b['anchor'] and a['trigger_offset']==b['trigger_offset']
    for k in ['actual_work_J','approach_peak_Nm','required_J','required_Nm','pulse_peak_Nm','balanced_capacity']:
        assert a['qualification'][k]==b['qualification'][k]
    assert a['later_alerts']and not a['opening'] and not b['later_alerts'] and b['opening'] and b['checks']['unobstructed']
    same={}
    for key,width,stride in sources:
        x,y=[get('P59',p/key,width)for p in [u,w]]
        n=diff(x,y);assert n>=a['trigger_offset']//stride-1
        same[key]=dict(equal_rows=n,stride=stride)
    print(a['at'],a['trigger_offset'],same['2.f64']['equal_rows'],a['residual_100ms_mean_N'],b['residual_100ms_mean_N'])
    write(O/'P66/过载重握.json',dict(a=a,b=b,matches=same,inspection=sha(Path(__file__)),formal=False))
if __name__=='__main__':assert __debug__;run()
