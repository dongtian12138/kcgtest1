"""Audit powered ring reversals separately from open-hand returns.
The original physical progress is never computed from a nominal lead."""
from pathlib import Path
import sys,tempfile,shutil
from 封版 import read,sha
from 比对实参 import report,write,root
from 位移拆分 import arm
def original(U,v,t):
    if (t/'finish/trajectory.csv').is_file():
        return arm(t)
    # A sealed experiment can be analysed without unpacking into its
    # original directory. The recorder's manifest remains authoritative.
    sys.path.insert(0,str(root.parent/'管理'))
    from 统一结果封存 import unpack
    row=read(U/v/'冷存'/t.name/'索引.json')['主试/finish/trajectory.csv']
    assert row['sha']==read(t/'manifest.json')['finish/trajectory.csv']
    assert shutil.disk_usage(U).free-row['size']>301*(1<<30)
    with tempfile.TemporaryDirectory(dir=U) as tmp:
        b=Path(tmp)/t.name
        (b/'finish').mkdir(parents=True)
        for name in ['manifest.json','result.json','finish/trajectory.csv.forces']:
            (b/name).symlink_to(t/name)
        with (b/'finish/trajectory.csv').open('xb') as g:
            unpack(row,g)
        return arm(b)
def observe(U,v,tag):
    t=U/v/'新策略/联试整程/整程'/tag;summary=report/v/'地面/整程'/(tag+'.json')
    s=read(summary);a=original(U,v,t)
    assert a['earlier_result']==s['receipt']['trial_result']
    assert a['ledger']==s['forces_sha'] and s['receipt']['trial_manifest']==sha(t/'manifest.json')
    steps={e['index']:e for e in s['ring_ledger']if e['kind']==6}
    assert len(steps)==len(a['segments'])
    rev=[]
    for y in a['segments']:
        j=y['action'];x=steps[j];n=x['samples'];seen=x['with_0_to_3_fingers'];assert sum(seen)==n
        y.update(loaded=n-seen[0],positive_all_three=seen[3],clock_steps=n)
        if y['hand_socket_deg']<0 and seen[0]<n:rev.append(j)
    a.update(code=sha(Path(__file__)),reader=sha(Path(__file__).parents[1]/'复握/位移拆分.py'),
             evidence=sha(summary),loaded_reverse_command=rev,
             max_angular_residual_deg=max(abs(y['closure_deg']) for y in a['segments']),
             motion_frame='net displacement between first and last recorded poses of each driven turn',
             hardware_equivalence_established=False,context='Initial alignment and mid-stroke reversal must be distinguished.')
    write(report/v/'地面/反向运动'/(tag+'.json'),a)
    print(tag,rev,[(z['action'],round(z['ring_socket_deg'],3),round(z['ring_socket_mm'],5),round(z['body_socket_mm'],5),z['loaded'])for z in a['segments']if z['change']])
if __name__=='__main__':assert __debug__;observe(Path(sys.argv[1]).resolve(),*sys.argv[2:4])
