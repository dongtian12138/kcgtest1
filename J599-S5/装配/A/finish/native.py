"""Compile the two-sided screw, spring and wrist model. No files outside this tree."""
from pathlib import Path
from functools import cache
import subprocess,os,hashlib,shutil,tempfile
from twin.build import LIB,SDK,HOME

@cache
def build(unit="continuous"):
    src=HOME/'finish'
    cc=shutil.which(os.environ.get('CXX','g++'))
    if not cc: raise RuntimeError('需要 C++17 编译器')
    args=[cc,'-std=c++17','-march=native','-fPIC','-shared', '-fno-gnu-unique', '-Wl,-Bsymbolic','-I'+str(src),
          '-O3','-ffp-contract=off','-Wall','-Wextra','-I'+str(SDK/'include'),
          '-I'+str(HOME/'physics'),'-I'+str(HOME/'control'),str(src/(unit+'.cpp')),
          str(LIB),'-Wl,-rpath,'+str(SDK)]
    tag=hashlib.sha256(repr(args).encode())
    tag.update(subprocess.check_output([cc,'--version']))
    tag.update(subprocess.check_output([cc,'-E','-march=native','-dM','-x','c++','-'],input=b''))
    for path in [LIB,Path(__file__),*sorted((SDK/'include/mujoco').glob('*.h')),
                 *[p for d in ('control','physics','finish') for p in sorted((HOME/d).iterdir()) if p.suffix in ('.hpp','.cpp')]]:
        tag.update(path.name.encode())
        tag.update(path.read_bytes())
    root=HOME/'bin'
    root.mkdir(exist_ok=True)
    out=root/(unit+'-'+tag.hexdigest()[:24]+'.so')
    if not out.is_file():
        with tempfile.TemporaryDirectory(dir=root) as q:
            tmp=Path(q)/'assembly.so'
            subprocess.run([*args,'-o',str(tmp)],check=True)
            os.replace(tmp,out)
    return out
