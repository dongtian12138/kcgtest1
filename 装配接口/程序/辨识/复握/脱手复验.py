"""Keep both observations. Compare every stream without overwriting or
merging restarts. Only the run reproducing all eight is admissible."""
from pathlib import Path
import numpy as np
import sys,json,hashlib
def sha(p):
    with p.open('rb')as g:return hashlib.file_digest(g,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def run(work,ev):
    tag='A_L01';x=work/'恢复前'/tag;y=work/'延长'/tag;report=ev/'离手保持'/(tag+'.json')
    d=read(report);rows={}
    for k,item in d['streams'].items():
        a,b=sha(x/k),sha(y/k)
        assert b==item['full']and item['matched'] and item['source']==item['sha']
        rows[k]=dict(before=a,corrected=b,identical=a==b)
    assert [k for k,r in rows.items()if not r['identical']]==['trace.csv.guard']
    key='trace.csv.guard'
    a,b=(np.memmap(i/key,'<f8','r').reshape(-1,78)for i in (x,y))
    assert np.array_equal(a[:,:3],b[:,:3])
    i,j=np.where(a.view('<u8')!=b.view('<u8'))
    assert set(a[i,1])=={274} and set(a[i,2])=={2}
    assert max(j)<=76 and not (set(j)&{*range(0,8),*range(9,43),*range(64,67),70,71})
    assert len(set(i))==168
    assert np.all(a[i,8]==0) and np.all(b[i,8]==1)
    out=dict(case=tag,program=sha(Path(__file__)),original_unaccepted=True,corrected_accepted=bool(d['observed']),
             observation=sha(report),channels=rows,stage=274,affected_packets=len(set(i)),different_columns=np.unique(j).tolist(),
             reference_shoulder=d['restoration']['shoulder'],restart_station=d['restoration']['station'])
    (ev/'撤手恢复核对.json').write_text(json.dumps(out,indent=1)+'\n')
    print('distinct packets',len(set(i)),'all motion streams identical')
if __name__=='__main__':
    assert __debug__;run(Path(sys.argv[1]),Path(sys.argv[2]))
