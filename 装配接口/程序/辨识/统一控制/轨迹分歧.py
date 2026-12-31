"""Compare independent tray starts. Finger, pose and physical streams are
used here *after* execution only. Scene identity and the first different
command are different facts. Do not splice any pair of trajectories."""
from pathlib import Path
import sys,math,hashlib
import numpy as np
from 比对实参 import report,sha,read,write,canonical
from 指令与驱动 import table
from 保护回读 import sample,data_hash
def first(x,y):
    n=min(len(x),len(y))
    for i in range(0,n,16384):
        a=x[i:min(n,i+16384)];b=y[i:min(n,i+16384)]
        if data_hash(a)==data_hash(b):continue
        c=np.any(a.view('<u8')!=b.view('<u8'),axis=1)
        return i+int(np.flatnonzero(c)[0])
    return n
def motion(root,tag):return root/'新策略/联试整程/整程'/tag
def run(U,v,tag):
    assert v!='V8'
    roots=[U/w for w in ('V8',v)];out=report/v/'独立起步';folders=[motion(g,tag)for g in roots]
    a,b=[read(f/'input.json')for f in folders]
    assert all(a[k]==b[k]for k in a if k!='source')and set(a)==set(b)
    files=[k for k in sorted(a['source'])if a['source'][k]!=b['source'][k]]
    reg=read(report/v/'统一登记.json')
    assert set(files)==set(reg['changes'])
    plain=[read(w/'manifest.json')for w in folders]
    prior,current=[read(report/k/'地面/整程'/(tag+'.json'))for k in ('V8',v)]
    assert prior['receipt']['trial_manifest']==sha(folders[0]/'manifest.json')and current['receipt']['trial_manifest']==sha(folders[1]/'manifest.json')
    assert all(not any(c[k]for k in ('from_grasp','entry_only','reuse','parent','branch','pickup_only')) for c in [a,b])
    keep={}
    for k in ['pickup/depth.npz','pickup/coordinates.npz','pickup/state.npz','start/entry.csv','start/packets.npz','start/tap.npz',
              'start/poses.npy','start/carry.npz','finish/cable_image.npz','wire_contact.json','harness.json']:
        if k not in plain[1]:continue
        assert plain[0][k]==plain[1][k],k
        keep[k]=plain[0][k]
    r0,r1=[read(w/'finish/request.json')for w in folders]
    assert r0['actions']==r1['actions'] and canonical(r0['actions'])==reg['actions']
    before,after=[s['corridor']for s in (r0,r1)]
    if v=='V10':expected=read(report/'扇区检验'/(tag+'.json'))['results'][0]['signal']
    elif v=='V9':expected=read(report/'V8/走线候选'/(tag+'.json'))['readings'][0]['result']
    else:raise ValueError(v)
    assert expected==canonical(after)
    t0=[read(w/'start/start.json')['log']['elapsed_s']for w in folders];assert t0[0]==t0[1]
    compared={}
    for path,w,lag in [('finish/trajectory.csv.poses',31,1),('finish/trajectory.csv.guard',78,32),
                       ('finish/trajectory.csv.sensing',14,32),('finish/m2_steps.f64',18,1),('finish/trajectory.csv.mesh',4,1),
                       ('2.f64',22,1),('bearing.f64',9,1),('pressure.f64',12,1)]:
        p='主试/'if '/'in path else '监测/'
        def readlog(g,t,source):
            folder=t if '/'in path else t.with_name(tag+'-meter')
            x=sample(folder/path,g/'冷存'/tag/'索引.json',p+path,w)
            count=source['receipt']['late']//lag
            assert path=='bearing.f64' or len(x)==count
            return x[-count:]
        x=readlog(roots[0],folders[0],prior);y=readlog(roots[1],folders[1],current)
        n=first(x,y);token=data_hash(x[:n]);assert token==data_hash(y[:n])
        compared[path]=dict(earlier=len(x),current=len(y),leading=n,stride=lag,same_shorter=n==min(len(x),len(y)),sha=token)
        del x,y
    z=dict(version=v,tag=tag,try_once=True,script=sha(Path(__file__)),program_delta=files,agreed=keep,
         old=prior['receipt']['trial_manifest'],current=current['receipt']['trial_manifest'],
         same_settings=canonical(b['settings']),same_plan=canonical(r0['actions']),
         same_image_estimate=before==after,old_direction=before['measurement']['relative_deg'],new_direction=after['measurement']['relative_deg'],
         identical_on_overlap=all(t['same_shorter']for t in compared.values()),records=compared,
         matches_predeclared_fit=expected==canonical(after))
    write(out/(tag+'.json'),z);print(tag,v,'same before approach',len(keep),'same wire estimate',before==after,[(n,u['leading'])for n,u in compared.items()],flush=True)
if __name__=='__main__':assert __debug__;run(Path(sys.argv[1]),*sys.argv[2:4])
