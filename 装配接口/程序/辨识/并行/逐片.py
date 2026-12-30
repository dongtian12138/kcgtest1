"""Compare all candidate classifications, witnesses and independent cuts."""
from pathlib import Path
import subprocess as sp,os,sys,csv,shutil,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from 整程 import sha,read
from 几何 import prepare,flags
def verify(model,files,name,where):
    src=model/'finish';w=files/('check_'+name);w.mkdir(exist_ok=True)
    cpu=w/'cpu';cpu.mkdir(exist_ok=True);gpu=w/'gpu'
    for k in ['surface.hpp','crossing.hpp','check.hpp']:shutil.copyfile(src/k,cpu/k)
    prepare(model,gpu)
    sdk=Path(__import__('mujoco').__file__).resolve().parent
    sp.run(['nvcc','-arch=sm_86','-std=c++17','--expt-relaxed-constexpr','--fmad=false','--ftz=false','--prec-div=true','--prec-sqrt=true','-O3','-Xcompiler','-fPIC,-ffp-contract=off','-I'+str(gpu),'-c',here/'逐片.cu','-o',w/'test.o'],check=True)
    sp.run(['g++','-std=c++17','-march=native','-ffp-contract=off','-O3','-I'+str(w),'-I'+str(sdk/'include'),here/'逐片.cpp',w/'test.o',*flags(gpu)[1:],'-o',w/'test'],check=True)
    spec=read(files/(name+'.json'));binary=files/(name+'.bin');assert spec['frames']==sha(binary)
    raw=w/'out.csv'
    with raw.open('wb')as fp:sp.run([w/'test',src/'socket.bin',binary],stdout=fp,check=True)
    with raw.open()as fp:rows=list(csv.DictReader(fp))
    assert len(rows)==len(spec['steps'])
    k=['candidates','audit_candidates','cross_gpu','audit_gpu','active','proper','extra','border','supplementary']
    summary={s:sum(int(r[s])for r in rows)for s in k}
    assert summary['cross_gpu'] and summary['audit_gpu'] and summary['active'] and summary['proper']
    where.mkdir(exist_ok=True,parents=True)
    result=dict(witness=spec,rows=len(rows),metrics=summary,socket=sha(src/'socket.bin'),columns=sha(raw),
        source={f.name:sha(f) for f in list(here.glob('逐片.*'))+[here/k for k in ('并行接口.hpp','相交.cu','几何.py')]+list(cpu.glob('*.hpp'))})
    (where/(name+'.json')).write_text(json.dumps(result,indent=1,ensure_ascii=False)+'\n')
    shutil.copyfile(raw,where/(name+'.csv'));print(name,summary,flush=True)
if __name__=='__main__':
    verify(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3],Path(sys.argv[4]).resolve())
