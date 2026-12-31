from 公用 import *
def bootstrap():
    h=read(G14.parent/'build.json')['source'];assert names(G14)==h
    assert canonical(h)==read(V/'统一登记.json')['candidate']['source']
    manifest={z.split('  ',1)[1]:z.split('  ',1)[0]for z in (S4/'校验.sha256').read_text().splitlines()}
    raw=names(B);assert len(raw)==145 and all(manifest['装配/C/'+k]==b for k,b in raw.items())
    assert manifest['验证/汇总/C_检查.json']==sha(S4/'验证/汇总/C_检查.json')
    info=read(B/'model_provenance.json')
    assert info['target']=='C' and info['metal_pairs']==128 and info['optical_shell']['dielectric_mm']==30.31
    assert info['mount_geometry']['lever_mm']==31.0
    base=names(K)
    assert set(base)==set(raw)
    overlay={k for k in h if h[k]!=base.get(k)}-{'data/grasp.xml','data/surfaces.npz','model_provenance.json','physics/mate_tables.hpp'}
    assert not any(d.startswith(('physics/','data/')) for d in overlay)
    assert {k for k in overlay if raw.get(k)!=base.get(k)}=={'finish/native.py'}
    assert overlay&set(raw)=={'challenge/study.py','control/load_guard.hpp','finish/cable_view.py','finish/check.hpp',
              'finish/continuous.cpp','finish/crossing.hpp','finish/drive.py','finish/native.py','finish/surface.hpp','run.py','twin/proof.py'}
    delta={k:(G14/k).read_bytes()for k in overlay if k!='finish/overlap.o'}
    k='finish/native.py'
    n=delta[k].decode().replace("'-shared','-I'+str(src)","'-shared', '-fno-gnu-unique', '-Wl,-Bsymbolic','-I'+str(src)")
    assert "'-Wl,-Bsymbolic'"in n and 'overlap.o'in n
    delta[k]=n.encode()
    k='finish/continuous.cpp';y=delta[k].decode()
    assert ref()==1.424 and y.count('fixture_reference=1.028000;')==1
    delta[k]=y.replace('fixture_reference=1.028000;',f'fixture_reference={ref():.6f};').encode()
    return {k:b.decode()if isinstance(b,bytes)else b for k,b in delta.items()}
def generate(v):
    base=bootstrap()
    if v=='P01':return base
    from 指令 import candidate
    return candidate(v,base)
def compileall(m):
    cmds=['nvcc','-arch=sm_86','-std=c++17','--expt-relaxed-constexpr','--fmad=false','--ftz=false',
         '--prec-div=true','--prec-sqrt=true','-O3','-Xcompiler','-fPIC,-ffp-contract=off','-c','overlap.cu','-o','overlap.o']
    sp.run(cmds,cwd=m/'finish',env=clean_env(),check=True)
    sp.run([sys.executable,'-Bu','-c',"""import sys,mujoco as mj
sys.path.insert(0,'finish')
from native import build
from twin.build import compile_unit
from physics.build_surface import prepare
from pathlib import Path
from ctypes import CDLL
c=mj.MjModel.from_xml_path('data/grasp.xml')
assert c.nq==30 and c.nuserdata==7 and c.joint('spin').qposadr[0]==29
for k in ['entry','prefix','continuous','early','spans']:
    x=compile_unit(k)if k in ['entry','prefix']else build(k)
    CDLL(str(x));print(k,x.name,flush=True)
print(prepare(Path.cwd()).name)
"""],cwd=m,env=clean_env(),check=True)
    return cmds
def build(v):
    safety(D)
    out=O/v;m=cmodel(v)
    if (out/'定版.json').exists():print('already built',v,spec(v)['root']);return
    delta=generate(v)
    assert not(D/v/'整程').exists()
    out.mkdir(parents=True,exist_ok=True)
    if not m.exists():shutil.copytree(B,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.log','*.pyc'))
    (m/'bin').mkdir(exist_ok=True)
    for k,s in delta.items():(m/k).write_text(s)
    cmd=compileall(m)
    before=names(B);after=names(m)
    assert all(after[k]==val for k,val in before.items() if k not in delta)
    assert all(before[k]==after[k]for k in ['finish/plant.hpp','finish/evaluate.py','main.py','physics/coupling.hpp','physics/mate_tables.hpp','physics/contact.hpp','physics/rod.hpp','physics/orbit.hpp','physics/root_bridge.hpp','data/surfaces.npz','data/grasp.xml','inspection.py','twin/sensor.py','twin/inhand.py'])
    assert sorted(after)==sorted(names(G14))
    assert not any(x in delta['finish/continuous.cpp'] for x in ('C_L','trial.id','trial.scene','trial.supply','J35_SLICE'))
    assert len(buildids(m))==6
    card=dict(baseline=before['model_provenance.json'],source=after,changes={k:d for k,d in after.items()if before.get(k)!=d})
    write(m.parent/'build.json',card)
    shutil.copyfile(G/'输入/控制.toml',D/v/'控制.toml')
    patch=[]
    for k in sorted(delta):
        if (G14/k).read_text()!=delta[k]:
            patch+=difflib.unified_diff((G14/k).read_text().splitlines(True),delta[k].splitlines(True),fromfile='G14/'+k,tofile=v+'/'+k)
    (out/'控制差异.patch').write_text(''.join(patch))
    (out/'.gitattributes').write_text('*.patch -text -whitespace\n')
    write(out/'定版.json',dict(version=v,stamp=now(),model='S4-C',pairs=128,baseline=card['baseline'],original=before,compiler=cmd,
        assembly=after,root=canonical(after),build=sha(m.parent/'build.json'),compiled=buildids(m),
        controls_vs_S4=sorted(card['changes']),settings=sha(D/v/'控制.toml'),controller_changes=sha(out/'控制差异.patch'),
        ground_control=sha(V/'统一登记.json'),reference=ref(),bench=sha(S4/'验证/汇总/C_检查.json'),script=sha(Path(__file__))))
    print('locked',spec(v)['root'])
if __name__=='__main__':assert __debug__;build(sys.argv[1])
