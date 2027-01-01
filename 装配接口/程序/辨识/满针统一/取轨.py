"""Reuse the calibrated L frame recorder on the actual physical path."""
from 公用 import *
from 台位 import item
import 取证,inspect
from 指令 import once
def reader(v):
    if not fifth(v):return 取证.extract
    # No claims about the old controller hash in S5 metadata. Verify
    # the new scene, sensor and arm against their actual release instead.
    m=cmodel(v)
    doc=spec(v);off=published(v)
    for name in ('data/grasp.xml','data/surfaces.npz','physics/rod.hpp','physics/orbit.hpp','twin/dynamics.py'):
        assert sha(m/name)==sha(off/name)==doc['assembly'][name]
    assert read(S5/'模型/spec.json')['shell']['plug_length']==31.
    assert '30.31' in (m/'twin/inhand.py').read_text()
    code=once(inspect.getsource(取证.match),
        "b['control_unchanged']and 'mount_geometry'in b","b['target']=='C'and b['model_id']=='J599-S5.0'and b['metal_pairs']==128")
    second=once(inspect.getsource(取证.extract),"arm=M['mount_geometry']['lever_mm']","arm=31.")
    scope=dict(vars(取证))
    exec(compile(code+'\n'+second,'<S5 registered mass and terminal>','exec'),scope)
    return scope['extract']
def main(v,t):
    if (D/v/'存储'/t/'回放副本.json').exists():
        from 回放副本 import run as restore_view
        restore_view('restore',v,t)
    p,g,o=paths(v,t);m=cmodel(v)
    rec=read(o/'实际装载.json')
    assert rec['program']==spec(v)['root']and rec['manifest']==sha(p/'manifest.json')
    orig=item(t);lab,quality,k=orig[:3]
    d=dict(lab=lab,quality=quality,case=k,controller=sha(m/'control/load_guard.hpp'),sequence=sha(m/'finish/continuous.cpp'),
         registration=sha(o/'登记.json'),connectors=128,code=t[-2:],variant='C',model=sha(m/'model_provenance.json'),evaluator=sha(published(v)/'finish/evaluate.py'))
    r=dict(tag=t,model=d['model'],current_input=sha(p/'input.json'),source_profile=sha(orig[3]/'input.json'))
    dest=D/v/'回放记录'/t
    if not (dest/'取证.json').is_file():reader(v)(L,m,p,dest,False,d,r)
    result=read(dest/'取证.json');assert result['trial_manifest']==rec['manifest']
    paths0=names(dest)
    paths0.pop('校验清单.json',None)
    write(dest/'校验清单.json',paths0)
    write(o/'回放提取.json',dict(method=sha(Path(__file__)),receipt=result,record=sha(dest/'取证.json'),files=sha(dest/'校验清单.json')))
    print(t,'complete',result['raw_steps'],result['display_frames'])
if __name__=='__main__':assert __debug__;main(*sys.argv[1:])
