"""Reread the brake cause from the last received 240 Hz samples. Hold,
transfer and pulse validity are taken from their real future intervals,
never from a past high torque. No independent from-tray claim."""
import json,math,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 合力核验 import read,sha,table,evaluate,series
from 承载回落 import detect
from 随环验收 import phase_audit
from 同姿量测 import same
def check(d,v):
    o=v/'合力';f=o/'回落登记.json';plan=read(f)
    assert plan['source']==sha(here/'承载回落.py')and plan['previous']==sha(o/'继承_follow.json')
    k=plan['first'];old=d/'复探继承/follow'/plan['trial'];p=d/'承载回落/C'/plan['trial']
    a=read(o/'继承_follow.json');assert a['all_shared']
    assert sha(p/'trace.csv.at_133')==plan['inherited']==sha(old/'trace.csv.at_133')
    assert sha(p.parent/'build.json')==read(p/'receipt.json')['build']==plan['control']
    assert read(p/'receipt.json')['source']==read(old/'receipt.json')['source']
    expected=detect(p,k)
    assert expected==plan['projected_event']==detect(old,k)
    event,=table(p/'trace.csv.decay');idx=expected['sample']
    assert int(event['step'])==expected['step']and abs(float(event['mean_peak'])-expected['peak'])<1.e-10
    assert abs(float(event['current'])-expected['now'])<1.e-10
    assert abs(float(event['threshold'])-expected['threshold'])<1.e-10
    shared=same(old,p)
    cut=int(event['step'])-int(series(p,'trace.csv.guard',78)[0,0])+32
    assert min(x['common']for x in shared.values()if x['width']not in (78,14))>=cut
    assert min(x['common']for x in shared.values()if x['width']in (78,14))>idx
    for x in [p,old]:
        assert not read(x/'run.json')['warnings']
    oldrec=evaluate(old,k);new=evaluate(p,k)
    assert oldrec==a['after']
    pre,=table(p/'trace.csv.preload');pulse,=table(p/'trace.csv.reserve')
    before,=table(old/'trace.csv.preload')
    pressure=table(p/'trace.csv.qualification')
    clock=phase_audit(p.parent/'模型',d/'合力输入/来源'/plan['trial'],p)
    # All frames acquired no later than the brake cause must have been
    # identical despite the change of controller binary.
    prior=read(o/'随环驱动.json')['exposures']
    shutter=float(event['age'])+float(table(p/'trace.csv.forces')[0]['t0'])
    same_shots=[x['frame']for x in clock['captures']if x['clock']<=shutter]
    for n in same_shots:
        name=f'phase_{n}.npz'
        with np.load(p/'camera'/name)as b,np.load(old/'camera'/name)as c:
            assert all(b[k].tobytes()==c[k].tobytes()for k in b.files)
    score=bool(pre['transfer']=='1' and pulse['active']==pulse['valid']=='1' and new['gate']['valid']=='1'
        and new['retained_mm']>=oldrec['retained_mm'] and max(new['during']['peak_finger_F123_N'])<=max(oldrec['during']['peak_finger_F123_N'])
        and not new['alarm'] and not new['during']['flange_steps'] and not new['during']['cable_contact_bytes'] and new['gate']['release']=='0')
    out=dict(code=sha(Path(__file__)),reader=sha(here/'合力核验.py'),reference=sha(f),scored=False,expected=expected,brake=event,
        compared_from=sha(o/'继承_follow.json'),shared=shared,steps_before=cut,images=same_shots,angles=clock,old_transfer=before,
        new_transfer=pre,probe=pulse,gate=pressure,baseline=oldrec,actual=new,meets_comparison=score,release_granted=new['gate']['release']=='1')
    (o/'回落对照.json').write_text(json.dumps(out,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
    print('trigger',event,'decision',score)
    print('end torque',before['loaded_Nm'],pre['loaded_Nm'],'active',pulse['active'],pulse['valid'])
    print(new['retained_mm'],new['during']['peak_finger_F123_N'],new['gate'])
if __name__=='__main__':assert __debug__;check(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
