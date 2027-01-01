"""Displacement controlled isolated EMI finger. Geometric nonlinearity, follower-free
radial gauge, two-sided unilateral springs. Each spring is connected through a
work-conjugate section average, no force curve prescribed at the gauge.
"""
from pathlib import Path
from 材料参数 import *
from 二次单元 import g,ccx,make,mesh_start,emi_sections
import subprocess as sp,sys,csv,time
def run(crest,t,level,steps=32,stiffness=3000.,read=False):
    tic=time.monotonic()
    bs=emi_sections(crest)
    profile_s=profile(crest)
    radius=np.interp(bs,*profile_s.T)
    folder,txt,tags,xyz,W,info=make('shield',t,level,crest)
    base=txt.split('*BOUNDARY')[0]
    ns=int(max(tags))+1;cnt=len(bs)
    name='arch_shield'
    # Three nodes per sample, central follower and two bounding cylindrical gauges.
    nodes=['*NODE'];elements=[];equations=[]
    drive=[];stop=[];centre=[]
    start=S['band_outer_r'];travel=0.36
    outer=start-radius
    inner=radius-t-S['band_base_r']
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
    if not read:
        (folder/(name+'.inp')).write_text(base+'\n'.join(txt)+'\n')
        job=sp.run([ccx,'-i',name],cwd=folder,capture_output=True,text=True)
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

        rows.append(dict(stroke_mm=time0*travel,CCX_N=abs(force[0,0]),root_N=force[1,0],base_N=force[2,0],
                    sum_N=ext.sum(),support_N=sup.sum(),balance_N=float(np.linalg.norm(force.sum(0))),
                    residual_N=abs(ext.sum()-abs(force[0,0])),dispmax_mm=float(max(abs(ux))),station_mm=float(bs[np.argmax(ext)]),active_count=int(np.sum(ext>1.e-3))))
    name=info['name']+('_k%g'%stiffness if stiffness!=3000. else '')
    x=np.array([[0.,0.,0.]]+[[q[k]for k in ('stroke_mm','CCX_N','base_N')]for q in rows])
    assert np.diff(x[:,0]).min()>0
    nominal=float(np.interp(start-S['Rsocket'],x[:,0],x[:,1]))
    print(name,'steps',len(rows),'N per tab',nominal,'s',round(time.monotonic()-tic,3),flush=True)
    file=result/(name+'.csv')
    with file.open('w')as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    assert rows[-1]['stroke_mm']>=travel-1.e-6 and max(z['balance_N'] for z in rows)<.001
    info.update(nominal_N=nominal,penalty_N_per_mm=stiffness,requested_steps=steps,
             max_equilibrium_error_N=float(max(r['balance_N'] for r in rows)),max_force_recovery_error_N=float(max(r['residual_N'] for r in rows)),
             gauge_stations_mm=bs.tolist(),crest_mm=crest)
    dump(result/(name+'.json'),info)
    if crest==S['band_crest_mm'] and t==S['band_thickness'] and level==3 and stiffness==3000.:
        np.savetxt(data/'shield_radial.csv',x,header='stroke_mm,CCX_N,base_N',comments='',delimiter=',',fmt='%.14g')
    return x
if __name__=='__main__':
    mesh_start()
    try:
        for arg in sys.argv[1:]:
            c,t,L,*opt=map(int,arg.split('_'))
            run(c/1000,t/1000,L,*opt,read=os.getenv('EMI_READ_ONLY')=='1')
    finally:g.finalize()
