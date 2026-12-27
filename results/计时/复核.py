"""Read the four previously timed runs. No changes to the physical experiment."""
from pathlib import Path
import json, hashlib,sys,csv
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
root,out=map(Path,sys.argv[1:])
dest=root/'sprint73'
reference=root/'check66/1864_uniform'
names=['improved1','raw1','raw2','improved2']
runs=[];files=[]
for label in names:
    p=dest/label
    doc=json.loads((dest/(label+'.json')).read_text())
    assert doc['label']==label and doc['affinity']==[6] and doc['outcome']=='SEATED_AND_LOADED'
    assert len(doc['matches'])==13
    for file,ok in doc['matches'].items():
        got=sha(p/file);want=sha(reference/file)
        assert ok and got==want,(label,file)
        files.append({'run':label,'file':file,'sha256':got})
    assert sha(p/'pickup/coordinates.npz')==sha(reference/'pickup/coordinates.npz')
    assert sha(p/'pickup/depth.npz')==sha(reference/'pickup/depth.npz')
    row={k:v for k,v in doc.items()if k not in ('matches','affinity')};runs.append(row)
def mean(k,group):return sum(e[k] for e in runs if e['original']==group)/2.
for k in ['wall_s','process_s','prefix_s','finish_wall_s','review_s']:
    a=mean(k,True);b=mean(k,False)
    print(k,'original',round(a,3),'optimized',round(b,3),'factor',round(a/b,3))
out.mkdir(exist_ok=True,parents=True)
for file,rows in [('整程同任务.csv',runs),('整程逐文件.csv',files)]:
    with (out/file).open('w',encoding='utf-8-sig',newline='')as f:
        table=csv.DictWriter(f,fieldnames=rows[0]);table.writeheader();table.writerows(rows)
