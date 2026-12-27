"""Displacement controlled isolated EMI finger. Geometric nonlinearity, follower-free
radial gauge, two-sided unilateral springs. Each spring is connected through a
work-conjugate section average, no force curve prescribed at the gauge.
"""
from pathlib import Path
from j599.reduced import *
import subprocess as sp,sys,re,csv,json,time
root=data.parent;out=root/'验证/力学'
def run(level,steps):
    folder=root/'构建/FEM'/('shield_L'+str(level))
    w=np.load(folder/'weights.npz')
    tags=w['tags'];W=w['W'];assert np.array_equal(w['z'],bs)
    base=(folder/'unit.inp').read_text().split('*BOUNDARY')[0]
    ns=int(max(tags))+1;cnt=len(bs)
    name='arch_shield'
    # Three nodes per sample, central follower and two bounding cylindrical gauges.
    nodes=['*NODE'];elements=[];equations=[]
    drive=[];stop=[];centre=[]
    start=S['band_outer_r'];travel=0.36
    stiffness=3000.
    outer=start-shield_r(bs)
    inner=shield_r(bs)-S['band_thickness']-17.35
    for j,z in enumerate(bs):
        c=ns+3*j
        centre.append(c);drive.append(c+1);stop.append(c+2)
        for l,x in enumerate([0.,10.,-10.]):nodes.append(f'{c+l},{x:.6f},0.,{z:.8f}')
        for k,gap in enumerate((outer[j],inner[j])):
            eid=20000+j*2+k
            label='G'+str(j)+'L'+str(k)
            elements.extend([f'*ELEMENT,TYPE=SPRINGA,ELSET={label}',f'{eid},{c},{c+k+1}',
                             f'*SPRING,ELSET={label},NONLINEAR','','%.10f,-1.00000000'%(-stiffness*(1-gap)),'0.,%.12f'%(-gap),'0.,1.00'])
        eq=[f'{c},1,1.']+[f'{t},1,{-v:.13e}' for t,v in zip(tags,W[j]) if v>1.e-14]
        equations+=['*EQUATION',str(len(eq))]+[','.join(eq[i:i+4])for i in range(0,len(eq),4)]
    def nset(label,x):return ['*NSET,NSET='+label]+list(map(str,x))
    txt=nodes+elements+equations+nset('MOVE',drive)+nset('BASE',stop)+nset('TAB',centre)
    txt+=['*BOUNDARY','FIXED,1,3','BASE,1,3','MOVE,2,3','TAB,2,3','*STEP,NLGEOM,INC=500',
           '*STATIC',f'{1/steps:.10f},1.,1.e-7,{1/steps:.10f}','*BOUNDARY',f'MOVE,1,1,{-travel:.10f}',
           '*NODE PRINT,NSET=TAB,FREQUENCY=1','U','*NODE PRINT,NSET=MOVE,TOTALS=ONLY,FREQUENCY=1','RF',
           '*NODE PRINT,NSET=FIXED,TOTALS=ONLY,FREQUENCY=1','RF',
           '*NODE PRINT,NSET=BASE,TOTALS=ONLY,FREQUENCY=1','RF','*END STEP']
    if 'read' not in sys.argv:
        (folder/(name+'.inp')).write_text(base+'\n'.join(txt)+'\n')
        job=sp.run([str(Path.home()/'.local/bin/connector-ccx'),'-i',name],cwd=folder,capture_output=True,text=True)
        (folder/(name+'.log')).write_text(job.stdout+job.stderr)
        if job.returncode or 'Job finished' not in job.stdout or '*ERROR' in job.stdout:
            print(job.stdout[-1500:],job.stderr[-400:],flush=True)
            raise RuntimeError('check input')
    r=(folder/(name+'.dat')).read_text().lower().split('displacements')[1:]
    rows=[]
    for z in r:
        a=z.split('total force');time0=float(a[0].splitlines()[0].split()[-1])
        ux=np.array([float(l.split()[1]) for l in a[0].splitlines()[1:] if len(l.split())==4])
        assert len(ux)==cnt
        force=np.array([list(map(float,q.split('increment')[0].split()[-3:])) for q in a[1:]])
        ext=stiffness*np.maximum(0.,time0*travel+ux-outer)
        sup=stiffness*np.maximum(0.,-ux-inner)
        raw=shield_one(14.1,offset=time0*travel-(start-S['Rsocket']),k_surface=stiffness)
        rows.append(dict(stroke_mm=time0*travel,CCX_N=abs(force[0,0]),root_N=force[1,0],base_N=force[2,0],
                    sum_N=ext.sum(),support_N=sup.sum(),balance_N=float(np.linalg.norm(force.sum(0))),
                    residual_N=abs(ext.sum()-abs(force[0,0])),dispmax_mm=float(max(abs(ux))),linear_N=raw['bore_N']))
    print('last',level,len(rows),rows[-1],flush=True)
    file=out/('屏蔽簧压缩_L'+str(level)+'.csv')
    with file.open('w')as fp:
        x=csv.DictWriter(fp,fieldnames=list(rows[0]));x.writeheader();x.writerows(rows)
    assert rows[-1]['stroke_mm']>=travel-1.e-6 and max(z['balance_N'] for z in rows)<.001
    return rows
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))

