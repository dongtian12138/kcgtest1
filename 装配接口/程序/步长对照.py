"""Pair higher-rate runs with the archived B4 initial states.
This is a sensitivity report only. It cannot replace an original grade.
"""
from pathlib import Path
import json,csv,argparse,hashlib
import numpy as np
root=Path(__file__).resolve().parents[1]
V=root/'验证/静摩擦'
def read(p):return json.loads(p.read_text())
def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def table(p,entries):
    with p.open('w',encoding='utf-8-sig',newline='')as fp:
        w=csv.DictWriter(fp,fieldnames=list(entries[0]),lineterminator='\n');w.writeheader();w.writerows(entries)
def baseline(tag):
    model=tag.split('_')[0]
    if model in ['A','B']:
        return V/'地面'/('B4-'+model+'-16-2042-local')/'证据.json'
    return V/'八例'/model/tag.split('_',1)[1]/tag/'证据.json'
def teeth(run,hz):
    f=run/'finish/trajectory.csv.mesh'
    val=np.memmap(f,dtype='<f8',mode='r').reshape(-1,4)
    with (run/'finish/trajectory.csv.forces').open()as fp:row=list(csv.DictReader(fp))
    # The last index=-1 entry is a three-second aggregate of steps
    # already in the action records, never another three seconds of motion.
    if int(row[-1]['index'])==-1:
        assert int(row[-1]['steps'])==3*hz
        row.pop()
    assert sum(int(t['steps'])for t in row)==len(val)
    u=val[:,1];i=int(np.argmax(u));w=round(.005*hz)
    assert abs(float(max(u))-max(float(t['max_thread'])for t in row))<1.e-6
    acc=np.r_[0.,u.cumsum()]
    j=int(np.searchsorted(np.cumsum([int(t['steps'])for t in row]),i+1))
    return dict(peak_N=float(u[i]),overlap_um=float(-1000.*min(0.,min(val[:,0]))),
        at_s=float(row[0]['t0'])+(i+1)/hz,action=int(row[j]['index']),
        mean5ms_N=float((acc[w:]-acc[:-w]).max()/w),samples=len(val),mesh_sha=digest(f))
def inspect(archive,reference=None):
    tag=archive.name.removesuffix('-2x')
    old=read(baseline(tag));q=read(archive/'input.json')
    flat=archive.with_name(archive.name+'-meter')
    meter=read(flat/'summary.json')
    assert meter['evidence_sha']==digest(archive/'result.json')
    assert q['sub']==8 and not any(q[k]for k in ('parent','from_grasp','branch','reuse','entry_only','pickup_only'))
    r=read(archive/'result.json')
    assert r['outcome']==meter['outcome']
    ref=old['load_record']
    raw=old['summary']
    assert q['scene']['id']==raw['id'] and q['scene']['mode']==raw['scene']
    for id,stage in enumerate(['transfer','entry','finish']):
        v=meter['stages'][stage]
        assert v['file_sha256']==digest(flat/f'{id}.f64')
        if id<2:
            assert v['file_sha256']==ref['stages'][stage]['file_sha256']
            assert v['steps']==ref['stages'][stage]['steps']
    assert meter['stages']['finish']['Hz']==2*ref['stages']['finish']['Hz']==15360
    checkpoint=read(archive/'finish/request.json')['initial']
    assert checkpoint==digest(archive/'start/carry.npz')
    if reference:
        b=read(reference/'input.json')
        assert {k for k in b.keys()|q.keys() if b.get(k)!=q.get(k)}=={'sub'}
        assert b['sub']==4 and digest(reference/'input.json')==old['receipt']['input.json']
        assert digest(reference/'start/carry.npz')==checkpoint
    detail={'doubled':teeth(archive,15360)}
    if reference:detail['reference']=teeth(reference,7680)
    return dict(teeth=detail,case=tag,reference_input_sha=old['receipt']['input.json'],input_sha=digest(archive/'input.json'),
        carry_sha=checkpoint,precheck='two matching load streams'if not reference else 'only sub differs, identical physical checkpoint and two load streams',
        reference_result_sha=old['receipt']['result.json'],result_sha=meter['evidence_sha'],
        transfer_sha=ref['stages']['transfer']['file_sha256'],entry_sha=ref['stages']['entry']['file_sha256'],
        start=raw['status'],doubled=r['outcome'],original_end_mm=raw['end_mm'],doubled_end_mm=r.get('final_depth_mm'),
        reference_min_stop_N=raw['hold_min_shoulder_N'],doubled_min_stop_N=r.get('hold',{}).get('stop_normal_sum_N',[None])[0],
        reference_peak_N=ref['maxima_N'],doubled_peak_N=meter['maxima_N'],reference_turns=raw['strokes'],
        doubled_turns=r.get('n_turns'),doubled_steps=meter['measured_steps'],extrapolation=sum(meter['extrapolated'].values()))
def collect(folder,source=None):
    out=V/'加密';out.mkdir(exist_ok=True,parents=True)
    items=[]
    for k in ['A_2042_local','B_2042_local','C_2042_local','TE_2042_local','TE_2034_edge']:
        ref=None
        if source:
            ref=source/('B4-'+k[0]+'-16-2042-local'if k[0]in 'AB'else k)
        ans=inspect(folder/(k+'-2x'),ref)
        print(k,ans['start'],ans['doubled'],ans['reference_peak_N'],ans['doubled_peak_N'])
        items.append(ans)
    rows=[]
    for r in items:
        row={k:v for k,v in r.items()if not k.endswith('_sha') and not isinstance(v,(list,dict))}
        for key in ['reference_peak_N','doubled_peak_N']:
            row.update({key+'_F'+str(i+1):v for i,v in enumerate(r[key])})
        for mode,info in r['teeth'].items():
            row.update({mode+'_thread_'+k:info[k] for k in ('peak_N','mean5ms_N','overlap_um','action')})
        rows.append(row)
    table(out/'频率比较.csv',rows)
    (out/'复核.json').write_text(json.dumps(items,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_root',type=Path);p.add_argument('--original',type=Path)
    ns=p.parse_args();collect(ns.run_root,ns.original)
