"""Verify the exact causal boundary of an isolated numerical experiment.
The stopped branch is preserved and counts as a stop on all comparisons."""
from 进度 import *
from 接触扇区 import get
from 试段 import control
from 同面见证 import revision,digest
def verify():
    v='P73';t='C_L15'
    folder='C_L15_13_18'
    names=['spanning_axis','witness_span']
    a,b=[D/v/'试段'/x/folder for x in names]
    x,y=[read(d/'登记.json') for d in (a,b)]
    assert x['inputs']==y['inputs'] and not x['scored'] and not y['scored']
    assert x['program']['bounded']==y['program']['bounded']
    assert x['program']['program']==y['program']['program']
    assert 'isolated_contact'not in x['program']
    h=y['program']['isolated_contact'];key='plant.hpp'
    src=cmodel(v)/'finish'/key;variant=D/v/'短测库'/names[1]/key
    assert sha(src)==h['base'] and sha(variant)==h['variant']
    assert variant.read_text()==revision(src.read_text())
    assert not (D/v/'短测库'/names[0]/key).exists()
    for f in (x,y):
        z=f['program'];w=D/v/'短测库'/z['mode']
        assert z['binary']==sha(w/'slice.so')and z['bounded']==sha(w/'slice.cpp')
        assert digest(control(v,z['mode']))==z['program']
    geometry=read(O/v/'同面见证检具.json')
    assert geometry['reference']==h['base'] and geometry['candidate']==h['variant']
    earlier=read(O/v/'初握核对'/(names[0]+'-'+folder+'.json'))
    later=read(O/v/'初握核对'/(names[1]+'-'+folder+'.json'))
    assert earlier['reason']=='unresolved physical witness'and not earlier['complete']
    assert earlier['registration']==sha(a/'登记.json')and later['registration']==sha(b/'登记.json')
    evidence={}
    for k,w in [('2.f64',22),('thread.f64',18),('trace.csv.guard',78),('trace.csv.sensing',14),('trace.csv.poses',31),('trace.csv.mesh',4)]:
        old=get(v,a/'记录'/k,w);new=get(v,b/'记录'/k,w)
        assert earlier['prefix'][k]['sha']==hashlib.sha256(old).hexdigest()
        assert later['prefix'][k]['sha']==hashlib.sha256(new).hexdigest()
        assert len(old)>0 and len(new)>len(old)
        assert np.array_equal(old.view('u8'),new[:len(old)].view('u8')),k
        evidence[k]=dict(rows=len(old),candidate=len(new),identical_prefix=earlier['prefix'][k]['sha'])
    rec=dict(simulation_only=True,scored=False,solver_change=h,assembly=x['program']['program'],reader=sha(Path(__file__)),
          geometry=sha(O/v/'同面见证检具.json'),original=sha(a/'登记.json'),proposed=sha(b/'登记.json'),streams=evidence,
          first=earlier['reason'],second=later['reason'],finished=later['complete'])
    write(O/v/'同面见证连续性.json',rec)
    print(rec['first'],rec['second'],rec['finished'],evidence['2.f64']['rows'],evidence['2.f64']['candidate'])
if __name__=='__main__':assert __debug__;verify()
