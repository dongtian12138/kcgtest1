"""Run four positions on the existing shell meshes.
Do not consume archived force histories or optimize an assembly outcome.
"""
from pathlib import Path
import argparse,subprocess as sp,sys,shutil,os,json
here=Path(__file__).resolve().parent
def solve(model,scratch):
    if shutil.disk_usage(scratch).free<308*2**30:raise ValueError('disk reserve')
    for k in ('medium','fine'):
        for d in [scratch,scratch/'te']:
            for body in ['P26_coupling_ring','S20_housing']:
                assert (d/k/(body+'.npz')).is_file()
    def call(prog,*params):
        sp.run([sys.executable,'-Bu',str(here/prog),*map(str,params)],check=True)
    for label,angles in [('reference',[150.127,338.127]),('held',[211.271,281.733])]:
        work=scratch/label
        work.mkdir()
        for k in ('medium','fine','te'):(work/k).symlink_to(scratch/k,target_is_directory=True)
        call('flanks.py',work,'--model',model,'--angles',*angles)
        call('distributed.py',work)
        for h in ('medium','fine'):
            for m in ('J599','TE'):
                for n in (0,1):
                    for part in ('S20_housing','P26_coupling_ring'):
                        for width in (.3,0.):
                            call('flanks.py',work,'--run',m,h,part,n,width)
        call('flanks.py',work,'--report',work)
        shutil.copyfile(work/'quadrature.json',work/'积分收敛.json')
        if label=='reference':call('work_fit.py','--ref',work)
    for h in ('medium','fine'):
        call('work_fit.py','--level',h,'--ref',scratch/'reference','--held',scratch/'held')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Use Python without -O.')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('meshes',type=Path)
    x=p.parse_args();solve(x.model.resolve(),x.meshes.resolve())
