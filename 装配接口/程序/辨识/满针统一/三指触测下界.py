"""Retrospective screen of relative lip measurements. Use the old
servo data, not the simulated body pose. This does not certify arrival,
predict unrecorded data, or change any score or actuator command."""
from 进度 import *
from 试段 import control
from 接触扇区 import get
import 口沿读数 as rim
import types
def check(v,source):
    d=D/v/source/'记录';p=d/'trace.csv'
    cfg=read(d.parent/'登记.json')
    assert not cfg['scored'] and not read(d/'run.json')['warnings']
    assert 'quant=0.1,' in (cmodel(v)/'branch/ready.py').read_text()
    sense=get(v,d/'trace.csv.sensing',14);allocation=get(v,d/'trace.csv.allocation',24)
    assert len(sense)==len(allocation)
    q=sense[:,4]
    assert np.max(np.abs(10*q-np.rint(10*q)))<1e-7
    observed=types.FunctionType(rim.detect.__code__,dict(rim.detect.__globals__,raw=lambda k,w:{14:sense,24:allocation}[w]))(p)
    marks=lines(d/'trace.csv.datum');odometer=lines(d/'trace.csv.policy')
    rows=[]
    for r in observed:
        j=int(r['j']);motion=next((x for x in odometer if int(x['index'])==j-11 and x['record']=='coast'),None)
        mark,=[x for x in marks if int(x['index'])==j]
        if not motion:continue
        means=np.array(r['line_avg'])
        measured=float(mark['reference'])-float(mark['observed'])
        finger=means.max()-means.mean()
        delta=float(mark['delta'])
        upper=float(motion['height_feed_mm'])+float(motion['height_sd_mm'])
        old=float(mark['advance'])-upper
        lower=measured-finger-.10
        rows.append(dict(sensor=j,stroke=j+3,rim_increment_mm=delta,measured_mm=measured,
                 historical_upper_mm=upper,least_advanced_deficit_mm=finger,
                 encoder_pair_mm=.1,earlier_gap_mm=old,gap_after_mm=lower-upper,
                 unresolved=delta<=.1,used_mean=(delta<=.1 and old>0.),
                 all_support=bool(delta<=.1 and lower>upper),sampling=r))
    return dict(host=v,source=source,entry=sha(d.parent/'登记.json'),
           observer=sha(Path(rim.__file__)),finger=hashlib.sha256(allocation.tobytes()).hexdigest(),
           wrench=hashlib.sha256(sense.tobytes()).hexdigest(),records=rows)
def run():
    # Three source labels may share part of a grasp. Never count these as
    # independent experiments. All comparisons are local conditional checks.
    sources=[('P70','接续试段/forward_budget/C_L11_209_258'),
           ('P70','同抓/forward_budget/support_check/C_L11_223_243'),
           ('P69','试段/wrist_rise/C_L17_193_228'),('P69','试段/support_check/C_L13_238_273'),
           ('P72','试段/wrist_rise/C_L19_193_213')]
    data=[check(v,s) for v,s in sources]
    identity=control('P69','whole_contact')
    assert identity==control('P70','whole_contact')==control('P72','whole_contact')
    write(O/'P73/三指触测下界.json',dict(formal=False,assessment=False,source=sha(Path(__file__)),
          controller=hashlib.sha256(identity.encode()).hexdigest(),origins=data))
    for z in data:
        for r in z['records']:
            if r['unresolved']:print(z['source'].split('/')[-1],r['stroke'],round(r['earlier_gap_mm'],4),round(r['gap_after_mm'],4),r['all_support'])
if __name__=='__main__':assert __debug__;run()
