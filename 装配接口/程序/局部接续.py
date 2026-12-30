"""Cold versus warm support and release checks on the actual compiled plant.
Use the recorded poses only as a fixed regression dataset."""
from 分离验证 import root,dest,np,Path,json,digest,sp,tempfile,emit,read,argparse
import mujoco as mj
sdk=Path(mj.__file__).resolve().parent
def run(model,target):
    source=Path(__file__).with_suffix('.cpp');f=dest/'交界位姿.npz'
    info=read(model/'model_provenance.json')
    binary=model/'finish/socket.bin'
    assert 'geometry_indices'in info and 'guide_envelope'in info
    assert digest(binary)==info['thread']['out_sha']
    assert info['separation']['algorithm']==digest(root/'模型/局部分离.hpp')
    poses=np.load(f,allow_pickle=False)
    with tempfile.TemporaryDirectory() as work:
        tool=Path(work)/'probe'
        sp.run(['g++','-std=c++17','-ffp-contract=off','-O3','-D_GLIBCXX_ASSERTIONS','-I'+str(sdk/'include'),
           *['-I'+str(model/k)for k in ('finish','physics','control')],str(source),str(sdk/'libmujoco.so.3.3.7'),
           '-Wl,-rpath,'+str(sdk),'-o',str(tool)],check=True)
        proc=sp.run([str(tool),str(binary)],input=np.ascontiguousarray(poses['frame'],dtype='<f8').tobytes(),
           capture_output=True,check=False)
        if proc.returncode:raise RuntimeError(proc.returncode,proc.stderr.decode()[:400],proc.stdout[-190:])
        y=np.fromstring(proc.stdout.decode(),sep=' ').reshape(-1,14)
    m=y[:,12]>=0
    assert len(y)==10716 and np.array_equal(y[:,0],np.arange(len(y)))and np.all(y[:,7:9]==[2,0])
    assert np.all(y[:,1]==64) and np.all(y[:,10]==1)
    assert np.all(y[m,13]==1) and y[m,12].max()<1.e-9
    assert np.max(abs(poses['old'][:-1]-y[:-1,5]))<1.e-9
    base=read(dest/'局部核查.json')
    assert abs(y[-1,5]*1000-base['new_final_um'])<1.e-8
    target.mkdir(exist_ok=True,parents=True)
    rows=[dict(index=int(a[0]),mask=int(a[1]),past_lookup=bool(a[2]),used_overlapping_points=int(a[9]),verified_points=int(a[10]),
           applied_um=float(a[5]*1000),restart_worst_difference=float(a[12]),released=bool(a[13]))for a in y[m]]
    label=info['target']
    emit(target/(label+'_接续.csv'),rows)
    output=dict(model=label,provenance=digest(model/'model_provenance.json'),input=digest(f),N=len(y),
        reindexed=len(rows),cleared=sum(x['released']for x in rows),maximum_cold_warm_difference=float(y[m,12].max()),
        beyond_20um=int(y[:,2].sum()),unresolved=0,original_threshold_um=20.,outer_limit_um=80.,
        first_um=y[0,5]*1000,last_um=y[-1,5]*1000,position_only=True)
    (target/(label+'_接续.json')).write_text(json.dumps(output,indent=2)+'\n')
    print(output)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path)
    p.add_argument('--out',type=Path,default=root/'验证/导向/起牙');a=p.parse_args();run(a.model,a.out)
