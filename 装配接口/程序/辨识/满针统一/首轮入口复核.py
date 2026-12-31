"""P51 was a start-up failure. P52 must launch independently on the
same hardware. Only the I/O import dependency is repaired."""
from 公用 import *
def check():
    left,right='P51','P52';t='C_L01'
    a,g,o=paths(left,t);b,k,r=paths(right,t)
    x=spec(left);y=spec(right)
    changed={i for i in x['assembly'] if x['assembly'][i]!=y['assembly'][i]}
    print(changed)
    assert changed<={'finish/视觉止口.py','finish/overlap.o'}and 'finish/视觉止口.py'in changed
    assert x['assembly']['finish/continuous.cpp']==y['assembly']['finish/continuous.cpp']
    assert read(o/'登记.json')['motion']==read(r/'登记.json')['motion']
    assert not (a/'manifest.json').exists()
    assert "ModuleNotFoundError: No module named '整程'"in a.with_suffix('.log').read_text()
    raw=read(b/'input.json')
    assert all(not raw[i]for i in ('from_grasp','reuse','branch','parent','entry_only','pickup_only'))
    signals={}
    for f in ['start/entry.csv','start/packets.npz','start/tap.npz','start/carry.npz','start/poses.npy','harness.json','wire_contact.json']:
        l=sha(a/f);rightvalue=sha(b/f);signals[f]=dict(initial=l,restart=rightvalue,same=l==rightvalue)
    assert all(r['same']for r in signals.values())
    result=dict(original=left,new=right,trial=t,reached_finish=False,counted=False,changed=sorted(changed),sleeve_sectors=48,case_setup=sha(o/'登记.json'),
        program=sha(Path(__file__)),reason='Missing helper module for the optical input, before the first rotation. Repaired by including those two functions and testing imports.',from_tray=True,prefix=signals)
    write(O/left/'入口故障.json',result)
    print(len(signals),'prefix files verified')
if __name__=='__main__':assert __debug__;check()
