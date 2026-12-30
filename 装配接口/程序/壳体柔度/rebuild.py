"""Rebuild two standard sizes and a fine mesh for each shell and run serially.
Use a new directory. Main Python needs NumPy and SciPy. --mesher is a Python
interpreter with NumPy and Gmsh's Python module. J599_CCX selects CalculiX.
"""
from pathlib import Path
import os,sys,shutil,subprocess as sp,argparse
source=Path(__file__).resolve().parent
def run(work,interpreter):
    work=work.resolve()
    if work.exists():raise FileExistsError('choose a new, empty location')
    work.parent.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(work.parent).free<304*2**30:raise RuntimeError('retaining 300 GiB free space')
    for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','CCX_NPROC_RESULTS','CCX_NPROC_EQUATION_SOLVER'):
        os.environ[name]='1'
    for te in (False,True):
        directory=work/'te'if te else work
        directory.mkdir(parents=True,exist_ok=True)
        for level,g in [('dual',(1.35,.04,.21)),('medium',(.90,.030,.18)),('fine',(.68,.022,.16))]:
            for k in ('S20_housing','P26_coupling_ring'):
                print('TE'if te else'J599',level,k,flush=True)
                with (directory/(k+'-'+level+'.log')).open('w')as f:
                    sp.run([interpreter,source/'mesh.py',k,level,*map(str,g),*(['--te']if te else[])],
                         cwd=directory,stdout=f,stderr=sp.STDOUT,check=True)
                def call(prog,*args):
                    sp.run([sys.executable,'-Bu',source/prog,level,k,*args],cwd=directory,check=True)
                call('load.py')
                if level=='dual':call('validate.py')
                call('quadratic.py','1','guided')
                for mode in ('guided','remote','backed'):call('quadratic.py','2',mode)
    sp.run([sys.executable,'-Bu',source/'summary.py',work,'--out',work/'evidence'],check=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scratch',type=Path)
    p.add_argument('--mesher',default=sys.executable);a=p.parse_args();run(a.scratch,a.mesher)
