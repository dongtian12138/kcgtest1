"""Sensitivity, causal controls and time-step checks for the handheld observation."""
from 整程核验 import *
groups=['resolution','controls','clock','boundary','material','dense']
def matrix(title):
    for code in 'ABC':
        if title=='resolution':
            for hz in (64000,128000,256000,512000,1024000):
                yield f'{code}_S3_{hz}',dict(code=code,hz=hz,full=hz==512000)
        if title=='controls':
            for mode in ('dense','flat','mirror','symmetric'):
                yield f'{code}_{mode}',dict(code=code,which=mode)
        if title=='clock':
            for rate in (.6,.9,1.25,1.55,1.85,2.2,2.8):
                for damp in (10.,30.,50.):
                    yield f'{code}_v{rate}_c{damp}',dict(code=code,rate=rate,damping=damp)
        if title=='boundary':
            for phase in range(0,120,10):
                yield f'{code}_phase{phase}',dict(code=code,phase=phase)
            for travel in [6.48,6.57,6.62,6.65,6.70,6.80]:
                yield f'{code}_end{travel}',dict(code=code,travel=travel)
            for spring in (2100.,2800.,4200.,4900.):
                yield f'{code}_k{spring}',dict(code=code,k=spring)
        if title=='material':
            for param,values in dict(mu_thread=[.08,.16],mu_cam=[.10,.22],mu_bearing=[.05,.12],pre=[.4,.60],
                height=[.18,.30],G_lip=[.6,1.4],G_ring=[.6,1.4],broad=[1-(1-L['broad_fraction'])*x for x in [.75,1.25,1.5]],
                mu_shield=[.06,.14],k_thread=[40000.,160000.]).items():
                for item in values:yield f'{code}_{param}_{item:.9g}',dict(code=code,**{param:item})
        if title=='dense':
            for hz in (256000,512000):
                yield f'{code}_dense_{hz}',dict(code=code,which='dense',hz=hz)
def solve(title,build,force):
    out=folder/title;out.mkdir(parents=True,exist_ok=True)
    for name,opts in matrix(title):
        if opts['code'] not in build:continue
        f=out/(name+'.json')
        if f.exists()and not force:continue
        try:run(**opts,output=f)
        except (RuntimeError,ValueError)as e:
            dump(f,dict(version=config['version'],options=opts,error=str(e),case=opts['code'],cycle_ok=False))
            print('failed',opts,e,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',nargs='+',choices=groups);p.add_argument('--build',default='ABC')
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    for g in a.group:solve(g,a.build,a.overwrite)
