"""Check an upper bound for interventions from past sensor packets only.
This is a screening test. Never use a waveform from another run to grade."""
from 进度 import *
from 封存 import sample
from 起扣复现 import pilot

def check(v,t,branch=None):
    p,g,o=paths(v,t)
    meta=read(o/'登记.json')
    assert meta['from_tray']
    case=read(p/'start/start.json')['case'];tick=case['quant']
    assert tick>0.
    if branch:
        q=D/v/branch/'记录';c='trace.csv.';stim=q/'trace.csv.sensing'
        a=pilot(v,stim,14)
        proof=read(q.parent/'登记.json')
        assert proof['case']==t and proof['scored']==False
        origin=sha(q.parent/'登记.json')
    else:
        q=p/'finish';c='trajectory.csv.'
        a=sample(v,t,'主试/finish/trajectory.csv.sensing',14)
        assert hashlib.sha256(memoryview(a)).hexdigest()==read(p/'manifest.json')['finish/trajectory.csv.sensing']
        origin=sha(o/'整程.json')
    starts=[int(y['index'])for y in lines(q/(c+'forces')) if int(y['act'])==6]
    # This check counts a superset. It does not assume positive loss,
    # three-finger backing or a valid independent torque test.
    chances=[];interval=[];context=[]
    for r in lines(q/(c+'datum')):
        j=int(r['index']);earlier=[x for x in starts if x<j]
        if not earlier or int(r['reject']) or float(r['success'])!=1:continue
        old=max(earlier)
        z=a[a[:,1]==old]
        if len(z)<24:continue
        delta=float(r['delta'])
        possible=max(0.,float(z[0,5]-z[:,5].min()))
        shifted=float(r['reference'])-float(r['observed'])
        spare=max(0.,possible-360./96.)*(7.62/360.)
        if shifted<14.605-7.85 or delta>tick:continue
        act=dict(source=old,datum=j,bin_mm=tick,rim_shift_mm=shifted,
          delta_mm=delta,wrist_deg=possible,above_takeup_mm=spare)
        context.append(act)
        if 0.<spare<=tick:chances.append(act)
        if 0.<spare<=delta+tick:interval.append(act)
    print(v,t,branch or '-',[(r['datum'],round(r['wrist_deg'],3),round(r['delta_mm'],4))for r in interval])
    return dict(origin=origin,tag=t,version=v,pilot=branch,unresolved_height=context,
      may_change=chances,interval_may_change=interval,sensing=hashlib.sha256(memoryview(a)).hexdigest(),
      marks=sha(q/(c+'datum')))
def main(tags):
    rows=[check(*x.split('/'))for x in tags]
    rows.append(check('P74','C_L15','试段/bearing_transfer/C_L15_253_273'))
    rows.append(check('P74','C_L15','同抓/bearing_transfer/observable_drive/C_L15_268_288'))
    write(O/'P75/重握余程筛查.json',dict(source=sha(Path(__file__)),sensor_only=True,
       labels_are_for_review=True,scored=False,upper_bound=True,rows=rows))
if __name__=='__main__':assert __debug__;main(sys.argv[1:])
