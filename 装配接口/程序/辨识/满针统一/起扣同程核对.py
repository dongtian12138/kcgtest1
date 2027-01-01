"""Compare complete earlier pulses with a later controller and a
longer trial. Hash every prefix before making a statement on seams.
Only the independent tray trajectory may be scored elsewhere."""
from 进度 import *
from 试段 import control
from 接触扇区 import get
def compare(paths0,notes):
    out=[]
    ref=O/'P73/起扣增矩筛查.json'
    spec=read(ref)
    for mode,end in paths0:
        name='C_L15_13_'+str(end)
        root=D/'P73/试段'/mode/name
        p=root/'记录'
        receipt=read(p/'receipt.json');q=read(root/'登记.json')
        assert q['case']=='C_L15' and not q['from_tray']and not q['scored']
        assert receipt['registration']==sha(root/'登记.json')
        program=hashlib.sha256(control('P73',mode).encode()).hexdigest()
        assert program==q['program']['program'] and 'isolated_contact'not in q['program']
        if mode=='rising_feed':assert program==spec['after']
        if mode=='guided_feed':assert program==spec['before']
        evidence=O/'P73/初握核对'/(mode+'-'+name+'.json')
        audit=read(evidence)
        assert audit['registration']==receipt['registration']and audit['receipt']==sha(p/'receipt.json')
        item=dict(mode=mode,program=program,through=end,source=sha(evidence),start=receipt['source'],
                reason=audit['reason'],actual_last=audit['stages'][-1],complete=audit['complete'],streams={})
        assert not out or out[0]['start']==item['start']
        for k,w in [('2.f64',22),('thread.f64',18),('trace.csv.guard',78),('trace.csv.sensing',14),('trace.csv.poses',31),('trace.csv.mesh',4)]:
            z=get('P73',p/k,w)
            assert hashlib.sha256(z).hexdigest()==audit['prefix'][k]['sha']
            for old in out:
                s=old['streams'][k]
                assert len(z)>=s['rows'] and hashlib.sha256(z[:s['rows']]).hexdigest()==s['sha']
            item['streams'][k]=dict(rows=len(z),sha=audit['prefix'][k]['sha'])
        out.append(item)
    write(O/'P73'/(notes+'.json'),dict(grants_score=False,identical_prefix=True,sensor=sha(ref),
                                      source=sha(Path(__file__)),sequence=out))
    print([(x['mode'],x['reason'],x['streams']['2.f64']['rows'])for x in out])
if __name__=='__main__':
    assert __debug__
    x=[('rising_feed',13),('pressure_axis',18)]
    if len(sys.argv)>1:x.append(('guided_feed',43))
    compare(x,'前次换抓前后' if len(x)==3 else '偏载调姿等效')
