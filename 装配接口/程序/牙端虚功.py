"""Run the normal-work reciprocal test at finite ends and along both loaded flanks.
The force oracle and energy-difference calculations use different transforms.
FCL checks the overlap sign on the corresponding pre-export triangle sets.
"""
from pathlib import Path
import numpy as np,json,subprocess as sp,tempfile,ctypes as ct,sys,csv,hashlib,argparse
from 物理回读 import Model,home,read,sha
def analyze(asset,directory):
    rec=read(asset/'model_provenance.json')
    m=Model.from_build(rec)
    assert m.half==.5 and rec['metal_law']['thread_N_per_mm_per_turn']==80000
    sys.path[:0]=[str(home.parent/'J599-S3/模型'),str(home.parent/'J599-R2/程序')]
    from 牙面检具 import Pair,read_pair
    from j599.dynamics import start_angle
    out=directory/'牙端';out.mkdir(exist_ok=True)
    items=[]
    if not all((directory/'导程回读'/(m.variant+'_'+v+'.csv')).is_file()for v in ('0p5','1p0','0p25')):
        raise ValueError('run 导程互易.py with --step .5 1 .25 first, in the same evidence directory')
    with tempfile.TemporaryDirectory()as scratch:
        scratch=Path(scratch);lib=scratch/'law.so'
        sp.run(['g++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared',str(Path(__file__).with_suffix('.cpp')),
            '-I'+str(asset/'finish'),'-o',str(lib)],check=True)
        law=ct.CDLL(str(lib)).elastic
        for step in (.5,1.,.25):
            name=m.variant+'_'+str(step).replace('.','p')
            source=directory/'导程回读'/(name+'.csv')
            a=np.genfromtxt(source,delimiter=',',names=True)
            # Both sides of the first contact transition plus regular controls
            # separated by 40 degrees, independent of the force outlier.
            idx=(a['angle_deg']<=46.) | ((a['angle_deg']>46)&(np.mod(a['angle_deg']-.127-50.+.001,40.)<.002))
            r=a[idx]
            shape=scratch/(name+'.bin');part=m.thread(shape,step)
            meta=read(source.with_suffix('.json'));assert part['out_sha']==meta['mesh_sha']
            q=Pair(list(read_pair(m.model/'表面'/f'threads_{step:.2f}.bin')))
            base=np.c_[r['depth_mm'],r['phi_rad']]
            for u in (1.,.25):
                dd=1.e-6*u;dt=1.e-7*u
                p=(base[:,None,:]+np.array([[0,0],[dd,0],[-dd,0],[0,dt],[0,-dt]])).reshape(-1,2)
                result=np.zeros((len(p),8));msg=ct.create_string_buffer(256)
                if law(len(p),str(shape).encode(),ct.c_void_p(p.ctypes.data),ct.c_void_p(result.ctypes.data),msg):raise ValueError(msg.value)
                val=result.reshape(-1,5,8);e=val[:,:,0]
                f=(e[:,1]-e[:,2])/(2*dd);tau=(e[:,3]-e[:,4])/(2*dt)
                for i,z in enumerate(r):
                    pose=val[i,0];cross=q.collide(*base[i])
                    assert bool(z['cross'])==bool(pose[6])==cross
                    assert z['ncontact']==pose[1]
                    items.append(dict(step_deg=step,probe_mm=dd,probe_rad=dt,angle_deg=z['angle_deg'],side=z['sign'],approach_um=z['microapproach_um'],
                      collision=cross,load_points=int(pose[1]),radial_points=int(pose[2]),radial_axial_N=pose[3],radial_moment_Nmm=pose[4],
                      stiffness_N_mm=80000.,energy_Nmm=pose[0],force_N=z['Fz_N'],energy_force_N=f[i],moment_Nmm=z['Mz_Nmm'],
                      energy_moment_Nmm=tau[i],force_error_N=abs(f[i]-z['Fz_N']),moment_error_Nmm=abs(tau[i]-z['Mz_Nmm']),
                      count_stable=bool(np.ptp(val[i,:,1])==0)))
            print(name,len(r),flush=True)
    with (out/(m.variant+'.csv')).open('w',encoding='utf-8-sig')as fp:
        wr=csv.DictWriter(fp,fieldnames=list(items[0]),lineterminator='\n');wr.writeheader();wr.writerows(items)
    loc=[q for q in items if abs(q['angle_deg']-38.127)<1.e-6 and q['side']==1 and q['approach_um']==8 and q['probe_mm']==1.e-6]
    s=dict(model=m.variant,poses=len(items)//2,comparisons=len(items),independent_FCL_agreement=True,
       changed_active_count=sum(not x['count_stable'] for x in items),max_force_error_N=max(x['force_error_N']for x in items),
       max_moment_error_Nmm=max(x['moment_error_Nmm']for x in items),end_effect=loc)
    (out/(m.variant+'.json')).write_text(json.dumps(s,indent=2,allow_nan=False)+'\n');print(m.variant,s['max_force_error_N'],s['max_moment_error_Nmm'],s['changed_active_count'])
if __name__=='__main__':
    pa=argparse.ArgumentParser(description=__doc__);pa.add_argument('build',type=Path);pa.add_argument('--out',type=Path,default=home/'验证/跨界')
    a=pa.parse_args();analyze(a.build,a.out)
