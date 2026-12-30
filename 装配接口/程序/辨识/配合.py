"""Match the last two *post-motion* clearance radii to the new connectors.
The registered L controller, its 128-pair score and original hand are immutable.
"""
import os,sys,hashlib,argparse,math,tempfile,shutil,json
from pathlib import Path
import numpy as np,mujoco as mj
base=Path(__file__).resolve().parents[2];sys.path.insert(0,str(base))
from 接口几何 import Model,read,sha
def adapt(L,src,dst):
    L=L.resolve(strict=True);src=src.resolve(strict=True);dst=dst.resolve()
    if dst.exists()or any(dst.is_relative_to(d)for d in (src,L,base)):raise FileExistsError(dst)
    sys.path.insert(0,str(L/'辨识'));import 运行 as reg
    raw=reg.setup();original=reg.names(raw)
    m=read(src/'model_provenance.json');z=Model.from_build(m);v=m['target']
    assert m['source_nq']==30 and 'tail_contact'in m and 'rib_intersection'not in m and m['control_unchanged']
    L0=z.S['plug_length'];R=z.S['ring_out'];half=L0/2
    with np.load(src/'data/surfaces.npz',allow_pickle=False)as w:
        x=-w['body_v'][:,2];t=-w['nut_v'][:,2]
        assert x.min()>=-1.e-4 and x.max()<=L0+1.e-4
        assert t.min()>.6 and t.max()+.6<L0
        assert np.linalg.norm(w['nut_v'][:,:2],axis=1).max()<R+.0001
        assert np.linalg.norm(w['body_v'][:,:2],axis=1).max()<R
    # Keep the existing outward rounding reserve of the TE calculation.
    limit=math.ceil((R+.001)*100)/100
    dst.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent)as staging:
        b=Path(staging)/'model'
        shutil.copytree(src,b,ignore=shutil.ignore_patterns('bin','__pycache__','*.log','*.pyc','*.so'))
        (b/'bin').mkdir(exist_ok=True)
        f='twin/clearance.py'
        txt=(b/f).read_text()
        assert txt.count('15.5067')==3 and txt.count('PAYLOAD_R=23.68')==1
        txt=txt.replace('PAYLOAD_R=23.68',f'PAYLOAD_R={limit}').replace('15.5067',str(half))
        assert f'fcl.Cylinder(PAYLOAD_R, {L0})'in txt
        (b/f).write_text(txt);m['diff'][f]['output']=sha(b/f)
        f='physics/extra.hpp'
        if limit!=23.68:
            s=(b/f).read_text();assert s.count('23.68 * s')==3
            (b/f).write_text(s.replace('23.68 * s',str(limit)+' * s'))
            m['diff'][f]=dict(source=sha(raw/f),output=sha(b/f))
        f='finish/evaluate.py'
        if v in ('A','B'):
            # A diagnostic with no pins cannot receive electrical credit.
            # Do not grant credit by weakening the registered 128-pair rule.
            shutil.copyfile(raw/f,b/f);m['diff'].pop(f,None)
        controls=['main.py','finish/evaluate.py','finish/continuous.cpp','finish/schedule.py','twin/sensor.py','twin/proof.py',
          'physics/root_bridge.hpp','physics/kit_constants.hpp','physics/kit.hpp','physics/pressure.hpp',
          'physics/orbit.hpp','data/kit.json','data/wiring.json']
        for k in original:
            if k.startswith(('control/','branch/','challenge/')) or k in controls:assert sha(b/k)==original[k],k
        sensor0=read(L/'条件/协议.json')
        # The rod's station, stiffness, damping, mass and support equations
        # are unchanged. Its one changed dimension is the lever of the plug.
        text=(raw/'physics/rod.hpp').read_text()
        assert text.replace('tip_z=.0310134;',f'tip_z={L0:.6f}e-3;')==(b/'physics/rod.hpp').read_text()
        for k,x in m['diff'].items():
            if x['output']:assert sha(b/k)==x['output'],k
        m['registered_L']=dict(launcher=sha(L/'工具/单次.py'),source=sha(L/'辨识/源码.json'),record=sha(L/'辨识/登记.json'),
            secondary_model=sha(src/'model_provenance.json'),program=sha(Path(__file__)),profile=sha(L/'条件/协议.json'),
            radial_extent_mm=R,clearance_radius_mm=limit,clearance_center_mm=half,clearance_length_mm=L0,
            cable_cores=32,physical_positions=128,active_pairs=m['metal_pairs'],unmodified_128_pair_check=True,
            kit_geometry='L registered original',policy='L',source_entries=len(original))
        (b/'model_provenance.json').write_text(json.dumps(m,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        b.rename(dst)
    print(v,'registered L',len(original),'unchanged checks',len(controls),'R',limit,'Z',half,flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('enable checks')
    a=argparse.ArgumentParser(description=__doc__)
    for name in ('project','source','output'):a.add_argument(name,type=Path)
    ns=a.parse_args();adapt(ns.project,ns.source,ns.output)
