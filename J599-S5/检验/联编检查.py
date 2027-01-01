"""Compile in a temporary full copy. No actuator or trajectory is started."""
from pathlib import Path
import numpy as np,mujoco as mj,json,ctypes as ct,sys,argparse,tempfile,shutil,hashlib,subprocess as sp
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def check(tag,dest):
    root=Path(__file__).resolve().parents[1];inp=root/'装配'/tag
    with tempfile.TemporaryDirectory(prefix='connection_check_') as w:
        p=Path(w)/('模型 '+tag)
        shutil.copytree(inp,p,ignore=shutil.ignore_patterns('__pycache__','bin','*.so'))
        sys.path.insert(0,str(p))
        from twin.build import compile_unit
        from finish.native import build
        from twin.data import HOME
        assert HOME==p and mj.__version__=='3.3.7'
        m=mj.MjModel.from_xml_path(str(p/'data/grasp.xml'));d=mj.MjData(m)
        mj.mj_forward(m,d)
        assert m.nq==30 and m.joint('spin').qposadr[0]==29 and m.joint('play').qposadr[0]==28
        assert np.isfinite(d.qacc).all() and not any(v.number for v in d.warning)
        assert int(m.nuserdata)==1016
        result=dict(kind=tag,version=mj.__version__,nq=m.nq,nv=m.nv,ngeom=m.ngeom,nmesh=m.nmesh,userdata=m.nuserdata,initial_forward_only=True,assembly_episode=False,targets={},input_sha={str(i.relative_to(p)):sha(i)for i in [p/'data/grasp.xml',p/'physics/coupling.hpp',p/'finish/plant.hpp',p/'twin/build.py',p/'finish/native.py']})
        for unit in ['prefix','entry','continuous']:
            library=compile_unit(unit) if unit!='continuous'else build(unit)
            assert library.is_relative_to(p)
            t=ct.CDLL(str(library))
            sym=sp.check_output(['nm','-D','-C',str(library)],text=True)
            assert not any(' u article::'in line for line in sym.splitlines())
            result['targets'][unit]=dict(compiled=True,loaded=True,unique_article_exports=0)
            print(tag,unit,'loaded',m.ngeom,flush=True)
        dest.mkdir(exist_ok=True,parents=True)
        (dest/(tag+'_联编.json')).write_text(json.dumps(result,indent=2,ensure_ascii=False,default=int)+'\n')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    p=argparse.ArgumentParser();p.add_argument('tag',choices=['A','B','C','TE']);p.add_argument('--dest',type=Path,required=True);a=p.parse_args()
    check(a.tag,a.dest)
