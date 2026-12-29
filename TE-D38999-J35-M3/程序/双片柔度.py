"""Quarter symmetry of one embossed blade. The two blades share only the captured end strips.
Positive X is radial, Y tangential and Z axial. Lengths mm, forces N.
"""
from pathlib import Path
import sys,json,hashlib,os,time,re,subprocess as sp
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'模型'))
from te38999 import config,data
root=data.parent;L=config['ratchet'];ccx=os.environ.get('M3_CCX',str(Path.home()/'.local/bin/connector-ccx'))
def section(y):
    return L['blade_base']-L['emboss_depth']*np.maximum(0.,1.-(y/L['emboss_halfwidth'])**2)**2
def calculate(level,roller=False):
    nx,ny,nz,ny1,steps=[(1,20,2,6,16),(2,38,3,12,24),(3,58,4,18,36),(4,76,6,24,48)][level-1]
    key=('roller'if roller else'keeper')+str(level)
    cwd=root/'构建/clip'/key;cwd.mkdir(parents=True,exist_ok=True)
    times=time.time();names=['LOAD','SUPPORT','XSYM','MID','SURF']
    sets={k:[]for k in names};p={};grid={};nodes=[];elements=[];eq=[]
    lim=.45
    B=L['emboss_halfwidth']
    Y=np.r_[np.linspace(0.,B,2*ny1+1),np.linspace(B,L['halfspan'],2*(ny-ny1)+1)[1:]]
    for i,j,k in np.ndindex(2*nx+1,2*ny+1,2*nz+1):
        if i%2+j%2+k%2>1:continue
        g=len(nodes)+1;grid[i,j,k]=g
        y=Y[j];x=section(y)+L['blade_t']*i/(2*nx);z=L['blade_width']*k/(4*nz)
        p[g]=[x,y,z]
        nodes.append(f'{g},{x:.12f},{y:.12f},{z:.12f}')
        if j==0:
            sets['XSYM'].append(g)
            if i==0:sets['LOAD'].append(g)
        if k==0:sets['MID'].append(g)
        if i in [0,2*nx] and k==0:sets['SURF'].append(g)
        if j==2*ny:sets['SUPPORT'].append(g)
    if not roller:
        for g in sets['SUPPORT'][1:]:
            eq+=['*EQUATION','2',f"{g},2,1.,{sets['SUPPORT'][0]},2,-1."]
    offsets=[(0,0,0),(2,0,0),(2,2,0),(0,2,0),(0,0,2),(2,0,2),(2,2,2),(0,2,2),
             (1,0,0),(2,1,0),(1,2,0),(0,1,0),(1,0,2),(2,1,2),(1,2,2),(0,1,2),
             (0,0,1),(2,0,1),(2,2,1),(0,2,1)]
    for i,j,k in np.ndindex(nx,ny,nz):
        ids=[grid[i*2+a,j*2+b,k*2+c]for a,b,c in offsets]
        elements.append(','.join(map(str,[len(elements)//2+1]+ids[:14]))+',')
        elements.append(','.join(map(str,ids[14:])))
    txt=['*HEADING','DTS reference dual blade, quarter model','*NODE']+nodes+['*ELEMENT,TYPE=C3D20R,ELSET=leaf']+elements
    txt+=['*MATERIAL,NAME=steel','*ELASTIC',f"{L['modulus_MPa']:.6f},{L['poisson']:.8f}",'*SOLID SECTION,ELSET=leaf,MATERIAL=steel']
    for name,ids in sets.items():txt+=['*NSET,NSET='+name,*map(str,ids)]
    txt+=eq+['*BOUNDARY','XSYM,2,2','MID,3,3','SUPPORT,1,1','*STEP,NLGEOM,INC=1000','*STATIC',f'{1/steps:.12f},1.,1.e-6,{1/steps:.12f}',
          '*BOUNDARY',f'LOAD,1,1,{lim:.10f}',
          '*NODE PRINT,NSET=SUPPORT,TOTALS=ONLY,FREQUENCY=1','RF','*NODE PRINT,NSET=LOAD,TOTALS=ONLY,FREQUENCY=1','RF',
          '*NODE PRINT,NSET=SURF,FREQUENCY=1','U','*END STEP']
    deck=cwd/'clip.inp';deck.write_text('\n'.join(txt)+'\n')
    job=sp.run([ccx,'-i','clip'],cwd=cwd,capture_output=True,text=True)
    (cwd/'solver.log').write_text(job.stdout+job.stderr)
    if job.returncode or 'Job finished'not in job.stdout or '*ERROR'in job.stdout:
        print(job.stdout[-1200:],job.stderr[-240:]);raise RuntimeError(key)
    dat=(cwd/'clip.dat').read_text().lower()
    ids=sorted(sets['SURF'])
    rows=[[0.,0.,0.]];motions=[np.zeros((len(ids),2))]
    for sl in dat.split('total force (fx,fy,fz) for set support')[1:]:
        base=sl.split('total force')[0]
        dt=float(base.splitlines()[0].split()[-1]);F0=float(base.strip().split()[-3])
        F1=float(sl.split('total force')[1].split('displacements')[0].strip().split()[-3])
        rows.append([dt*lim,4*F1,4*abs(F1+F0)])
        a=np.asarray([list(map(float,v.split()))for v in sl.split('displacements')[1].splitlines()if len(v.split())==4])
        assert np.array_equal(a[:,0],ids)
        motions.append(a[:,1:3])
    loads=np.asarray(rows)
    assert np.all(np.diff(loads[:,1])>0.) and len(loads)>=steps and loads[:,2].max()<5.e-5
    np.savetxt(cwd/'force.csv',loads,delimiter=',',comments='',header='centre_mm,radial_N,residual_N',fmt='%.12g')
    np.savez_compressed(cwd/'field.npz',u=motions,p=np.array([p[i][:2]for i in ids]),q=loads[:,0])
    ref=np.array([.09,.21,.28,.39,.42])
    stats=dict(level=key,mesh=[nx,ny,nz],count_elements=nx*ny*nz,nodes=len(nodes),steps=steps,
         E_MPa=L['modulus_MPa'],span=2*L['halfspan'],gauge_mm=ref.tolist(),force_N=np.interp(ref,*loads[:,:2].T).tolist(),
         max_balance_N=float(loads[:,2].max()),input_sha256=hashlib.sha256(deck.read_bytes()).hexdigest())
    print(key,round(time.time()-times,1),stats['force_N'],stats['max_balance_N'],flush=True)
    (root/'验证/力学'/(key+'.json')).write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
    for s in sys.argv[1:]:calculate(int(s[-1]),s.startswith('r'))
