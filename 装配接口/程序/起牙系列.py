"""Compare baseline, integration, contact-grid and dimensional hypotheses.
All cases are separate tray starts, including interrupted transfers.
"""
from pathlib import Path
import numpy as np,json,csv,hashlib,argparse
root=Path(__file__).resolve().parents[1]
def sha(f):
    with f.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def read(f):return json.loads(f.read_text())
def main(ref,folder,out):
    source=read(ref/'input.json')
    assert source['sub']==4 and not any(source[k]for k in ('branch','from_grasp','entry_only','pickup_only','parent','reuse'))
    assert source['scene']['id']==2034
    start=sha(ref/'start/carry.npz')
    rows=[];proof=[]
    def stages(run):
        r=read(run/'result.json');meter=run.with_name(run.name+'-meter')
        m=read(meter/'summary.json');ph=m['stages']
        assert m['outcome']==r['outcome']and sha(run/'result.json')==m['evidence_sha']
        for j,k in enumerate(('transfer','entry','finish')):
            assert ph[k]['file_sha256']==sha(meter/f'{j}.f64')
        return m,{k:ph[k]['file_sha256']for k in ('transfer','entry')}
    prev,pre=stages(ref)
    for variant,build_name in [('nominal','base'),('2x','base'),('grid','refined'),('tight','tight'),('loose','loose')]:
        trial=ref if variant=='nominal'else folder/('C_2034_edge-'+variant)
        i=read(trial/'input.json');s=i['source'];r=read(trial/'result.json')
        other=source['source'];changed=[k for k in sorted(s.keys()|other.keys())if s.get(k)!=other.get(k)]
        diff=sorted(k for k in i.keys()|source.keys() if k!='source'and i.get(k)!=source.get(k))
        grid_change=variant in ('grid','tight','loose')
        assert diff==(['sub']if variant=='2x'else[])and changed==(['finish/socket.bin']if grid_change else[])
        assert sha(trial/'start/carry.npz')==start
        m,check=stages(trial);assert check==pre
        if variant in ('tight','loose'):
            dims=read(root/'验证/压力/公差'/(variant+'-参数.json'))
            assert s['finish/socket.bin']==dims['sha256']
            a,b=dims['external_pitch_d_mm'],dims['internal_pitch_d_mm']
        else:a=40.2336;b=40.5638
        aborted=r['outcome'].startswith('STOP')
        detail=read(root/'验证/压力'/(('逐步'if variant=='nominal'else'加密/逐步' if variant in ('grid','2x')else '公差/逐步'))/(trial.name+'.json'))
        assert detail['receipt']==m['evidence_sha']
        p=detail['exception'];assert bool(p)==aborted
        peak=m['maxima_N']
        rows.append(dict(label=variant,mesh_deg=.25 if variant=='grid' else .5,hz=i['sub']*1920,
            external_pitch_d_mm=a,internal_pitch_d_mm=b,outcome=r['outcome'],
            trigger_depth_mm=p['depth']if aborted else None,trigger_um=-1000*p['min_d_mm']if aborted else None,
            final_mm=r.get('final_depth_mm'),minimum_shoulder_N=r.get('hold',{}).get('stop_normal_sum_N',[None])[0],
            F1_N=peak[0],F2_N=peak[1],F3_N=peak[2],result_sha256=m['evidence_sha']))
        proof.append(dict(run=trial.name,variant=variant,build=build_name,only_changed_fields=changed+diff,
            thread_sha256=s['finish/socket.bin'],transfer_and_entry=check,checkpoint_sha256=start,
            input_sha256=sha(trial/'input.json'),result_sha256=m['evidence_sha']))
    out.mkdir(exist_ok=True,parents=True)
    with (out/'控制变量.csv').open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    (out/'同起点.json').write_text(json.dumps(proof,indent=2)+'\n')
    print('same pre-contact inputs',len(proof),[v['outcome']for v in rows])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('reference',type=Path);p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path,default=root/'验证/压力/公差');a=p.parse_args();main(a.reference,a.folder,a.out)
