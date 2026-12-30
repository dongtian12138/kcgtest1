"""Inspect a completed 30-coordinate run with the original Kit ordering."""
from pathlib import Path
import os,json,argparse,subprocess as sp,sys,hashlib
base=Path(__file__).resolve().parent.parent
def read(f):return json.loads(f.read_text())
def sha(f):
    with f.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def check(src,model,path,out):
    assert src.resolve()!=model.resolve()
    pre=read(path/'input.json');m=read(model/'model_provenance.json');status=read(path/'result.json')
    assert m['source_nq']==30 and m['control_unchanged']and 'kit_bridge'in m
    assert not any(pre[v]for v in ('entry_only','pickup_only','reuse','from_grasp','branch','parent'))
    assert pre['policy']=='L' and pre['sub']==4
    assert all(sha(model/n)==h for n,h in pre['source'].items())
    same=[k for k in pre['source']if k.startswith(('control/','branch/','challenge/'))]
    for k in same+['physics/kit.hpp','physics/kit_constants.hpp','physics/root_bridge.hpp','physics/pressure.hpp','finish/evaluate.py','main.py']:
        assert sha(src/k)==sha(model/k),k
    for k in ('finish/plant.hpp','finish/socket.bin','data/grasp.xml','physics/coupling.hpp'):
        assert m['diff'][k]['output']==sha(model/k)
    doc=read(path/'harness.json')
    assert doc['mechanical_positions']==128 and doc['kit_order']==[3,2,1]
    out.mkdir(parents=True,exist_ok=True)
    def execute(script,*args):
        sp.run([sys.executable,'-Bu',str(base/script),*map(str,args)],cwd=base,check=True)
    execute('L载荷.py',model,path,path.with_suffix('.log'),src,'--out',out/'读数')
    execute('力峰时间.py','--trial',path,'--out',out/'指力')
    execute('接触守恒.py',path,'--out',out/'守恒')
    execute('分离记录.py',model,path,'--out',out/'局部')
    if (path/'start/poses.npy').exists():
        execute('实手/相机与线束.py','--run',model,path,'--out',out/'取点')
    if (path/'finish/trajectory.csv.poses').exists():
        execute('实手/触面读回.py',model,path,'--out',out/'指面')
    evidence=read(out/'读数'/(path.name+'.json'));live=read(out/'指力'/(path.name+'.json'))
    assert live['result']==sha(path/'result.json')==evidence['meter']['evidence_sha']
    h=doc
    result=dict(experiment=path.name,model=m['target'],build=sha(model/'model_provenance.json'),
        files=len(pre['source']),control_same_count=len(same),from_tray=True,policy='L',kit_order=doc['kit_order'],
        sleeve='J599 S3'if m['target']=='C'else'TE M3.1',sensor_hz=doc['bridge_hz'],nodes=doc['nodes'],output_model_Nm=h['drive_cap_Nm'],
        transmission=h['motor_ratio'],core_count=h['core_count'],pairs=h['mechanical_positions'],
        input=sha(path/'input.json'),result=sha(path/'result.json'),outcome=status['outcome'],hand_model='rib_intersection'in m,
        calibrated_outlet='mount_geometry'in m,scope='additional real-hand model, separate from the baseline-4 scores')
    (out/(path.name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print('Verified',path.name,len(pre['source']),status['outcome'])
if __name__=='__main__':
    if not __debug__:raise SystemExit('checks require Python without -O')
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','model','run','out'):p.add_argument(key,type=Path)
    a=p.parse_args();check(a.source.resolve(),a.model.resolve(),a.run.resolve(),a.out.resolve())
