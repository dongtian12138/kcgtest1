"""Compare exported sources, hardware scene and actual compiler output.
Read only. No controller files, CAD, images or run directories are uploaded."""
from pathlib import Path
import sys,os,json,zipfile,hashlib,ast
from 比对实参 import sha,read,canonical,write,report,root
here=Path(__file__).resolve().parent
def profile(U,v):
    folder=report/v;s=read(folder/'统一登记.json');model=U/v/'新策略/联试整程/A/模型'
    name='J599-'+v+'-地面统一控制'
    package=root.parent/'交付件/同版地面'/(name+'.zip');unpacked=U/'打包试读'/name
    assert package.with_suffix('.sha256').read_text().split()[0]==sha(package)
    with zipfile.ZipFile(package)as z:
        assert z.testzip()is None
        for item in z.namelist():
            assert item.startswith(name+'/')
            assert hashlib.sha256(z.read(item)).hexdigest()==sha(unpacked/item.split('/',1)[1])
    b=read(unpacked/'控制清单.json');assert b['registration']==sha(folder/'统一登记.json')
    assert all(sha(unpacked/'模型'/k)==sha(model/k)==h for k,h in b['sources'].items())
    assert b['model_build']==canonical(b['sources'])==s['candidate']['source']
    for k in b['assets']:assert sha(unpacked/k)==b['assets'][k]
    assert b['assets']['统一仿真.py']==sha(here/'统一仿真.py')
    files={x.name:sha(x)for x in (unpacked/'模型/bin').iterdir()if x.suffix in ('.so','.bvh')}
    assert len(files)==6
    checked={}
    for n,h in files.items():
        original,=[k for k,y in b['compiled'].items() if h==y and k.split('-')[0]==n.split('-')[0]]
        assert (model/'bin'/original).read_bytes()==(unpacked/'模型/bin'/n).read_bytes()
        checked[n]=dict(registered=original,sha=h,byte_equal=True)
    manifest=read(model/'model_provenance.json')
    assert manifest['target']=='A' and manifest['metal_pairs']==0
    z=U.parents[1];official={}
    for case in ('A','B','C','TE'):
        m=z/'构建'/case/'模型'
        official[case]={k:sha(m/k) for k in ('model_provenance.json','finish/socket.bin','physics/mate_tables.hpp','data/surfaces.npz','physics/coupling.hpp')}
    assert all(b['sources'][k]==h for k,h in official['A'].items())
    for x in ('model_provenance.json','physics/mate_tables.hpp','data/surfaces.npz'):
        assert len({r[x] for r in official.values()})==4
    protocol=read(model/'finish/protocol.json')
    source=ast.parse((model/'finish/光学接口.py').read_text())
    keys=[k.slice.value for k in ast.walk(source)if isinstance(k,ast.Subscript) and isinstance(k.value,ast.Name)and k.value.id=='params']
    assert keys==['inputs']
    fresh=read(unpacked/'任务.json');assert set(fresh)=={r['tag']for r in s['cases']}
    record=dict(version=v,check=sha(Path(__file__)),zip=sha(package),registration=b['registration'],model=manifest['version'],
         target=manifest['target'],metal_pairs=manifest['metal_pairs'],controllers=b['settings'],actions=b['actions'],
         sources=len(b['sources']),source=b['model_build'],assets=b['assets'],bin=checked,
         calibration_metadata=protocol['model'],optical_input_fields=keys,reference_files=official,
         note='The thread data is shared. Matching mesh, internal tables and model provenance identify the A build. A clean extraction and recompile test is separate from a fresh assembly.')
    write(folder/'本机包回读.json',record)
    print(v,len(files),len(b['sources']),len(fresh),record['zip'][:15],keys)
if __name__=='__main__':assert __debug__;profile(Path(sys.argv[1]).resolve(),sys.argv[2])
