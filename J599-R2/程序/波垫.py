"""A nonlinear, three-dimensional 1/(2n) wave spring sector under two smooth platens.
Open-source CalculiX. Coordinates in mm, stresses in MPa and forces in N.
"""
from pathlib import Path
import math,numpy as np,os,sys,json,csv,subprocess as sp,re
from j599 import config,data
L=config['ratchet'];src=data.parent
ccx=os.environ.get('J599_CCX',str(Path.home()/'.local/bin/connector-ccx'))
def make(nt,nr,nz,pre=.55,E=193000.,nu=.3,nsteps=60,scale=1.,ks=4800.,annular=False,shift=0.,shoulder=None,strict=False):
    ri,ro=L['wave_ri'],L['wave_ro'];t=L['wave_thickness']*scale
    n=L['wave_count'];alpha=math.pi/n
    h=L['wave_high']-L['wave_low']+pre;dist=h-t-.059
    if min(nt,nr,nz)<1 or pre<=0 or dist<=0:raise ValueError()
    r=(ri+ro)/2;I=(ro-ri)*t**3/12
    C=math.pi*E*I*n**4/(4*r**3)
    nodes=[];fixed=[];equiv=[];el=[];upper=[];lower=[];rails=[];plate=[];ends=[];centres=[];gaps=[]
    grid={};diameters=[]
    def xyz(i,j,k):
        a=alpha*j/(2*nt);r1=ri+(ro-ri)*i/(2*nr);z=.5*(h-t)*(1.-math.cos(n*a))+t*k/(2*nz)
        return (r1*math.cos(a),r1*math.sin(a),z)
    def node(p):
        nodes.append(','.join([str(len(nodes)+1)]+[f'{x:.11f}'for x in p]))
        return len(nodes)
    for i,j,k in np.ndindex(2*nr+1,2*nt+1,2*nz+1):
        if i%2+j%2+k%2>=2:continue
        a=node(xyz(i,j,k));grid[i,j,k]=a
        if i==0 or i==nr*2:diameters.append([a,*xyz(i,j,k),i==0])
        if j==0:fixed.append(a)
        if j==2*nt:
            equiv.extend(['*EQUATION','2',f'{a},2,{math.cos(alpha):.12f},{a},1,{-math.sin(alpha):.12f}'])
        if k==0 or k==2*nz:
            x,y,z=xyz(i,j,k);gap=(h-z if k>0 else z)-1.e-6  # 1 nm preclosure removes the unloaded rigid translation
            # Prevent lateral restraint: a massless vertical follower samples node z,
            # carrying no in-plane load. Unilateral penalty is per covered patch area.
            w=(.5 if i in [0,2*nr]else 1.)*(.5 if j in [0,2*nt]else 1.)
            area=(ro-ri)/(2*nr)*r*alpha/(2*nt)*w*(1.34 if (i+j)%2==0 else 1.33)
            plane=(L['face_ri'] if k>0 else config['shell']['ring_relief_radius'])
            nominal=math.hypot(x,y)
            inner=(k==0 and shoulder is not None and nominal+shift<=config['shell']['collar_r'][2])
            if inner:gap+=shoulder
            if gap<=dist+.06 and (not annular or nominal+shift>=plane-1.e-9 or inner):
                mid=node((x,y,z));other=node((x,y,z+(4.0 if k else -4.0)))
                (upper if k else lower).append(other)
                centres.append(mid);gaps.append((k>0,gap,area,inner))
                rails.append((mid,other,gap,area))
                equiv.extend(['*EQUATION','2',f'{mid},3,1.,{a},3,-1.'])
    for i,j,k in np.ndindex(nr,nt,nz):
        offsets=[(0,0,0),(2,0,0),(2,2,0),(0,2,0),(0,0,2),(2,0,2),(2,2,2),(0,2,2),
                 (1,0,0),(2,1,0),(1,2,0),(0,1,0),(1,0,2),(2,1,2),(1,2,2),(0,1,2),
                 (0,0,1),(2,0,1),(2,2,1),(0,2,1)]
        ids=[grid[i*2+a,j*2+b,k*2+c] for a,b,c in offsets]
        el.append(','.join(map(str,[len(el)//2+1]+ids[:14]))+',')
        el.append(','.join(map(str,ids[14:])))
    for j,(m,a,g,area) in enumerate(rails):
        tag='G'+str(j+1)
        plate.extend(['*ELEMENT,TYPE=SPRINGA,ELSET='+tag,f'{j+nr*nt*nz+1},{m},{a}',
               '*SPRING,ELSET='+tag+',NONLINEAR','',f'{-ks*area*(2.9-g):.10f},-2.9',f'0.,{-g:.12f}','0.,1.0'])
    def nset(name,ids):return ['*NSET,NSET='+name]+list(map(str,ids))
    lines=['*HEADING','J599 reference washer, frictionless parallel stops','*NODE']+nodes+['*ELEMENT,TYPE=C3D20R,ELSET=washer']+el+[
       '*MATERIAL,NAME=steel','*ELASTIC',f'{E:.9f},{nu:.9f}','*SOLID SECTION,ELSET=washer,MATERIAL=steel']+plate+equiv
    lines+=nset('LOW',lower)+nset('TOP',upper)+nset('SYM',fixed)+nset('CONTACT',centres)+nset('RADIAL',[v[0]for v in diameters])
    lines+=['*BOUNDARY','LOW,1,3','TOP,1,2','CONTACT,1,2','SYM,2,2',
       '*STEP,NLGEOM,INC=1200','*STATIC',f'{1/nsteps:.12f},1.,1.e-6,{1/nsteps:.12f}',
       '*BOUNDARY',f'TOP,3,3,{-dist:.12f}',
       '*NODE PRINT,NSET=low,TOTALS=ONLY,FREQUENCY=1','RF','*NODE PRINT,NSET=top,TOTALS=ONLY,FREQUENCY=1','RF',
       '*NODE PRINT,NSET=contact,FREQUENCY=1','U','*NODE PRINT,NSET=radial,FREQUENCY=1','U','*END STEP']
    if strict:
        i=lines.index('*STATIC')+2
        lines[i:i]=['*CONTROLS,PARAMETERS=FIELD','0.00005,0.002,,,0.0002']
    params=dict(strict=strict,shoulder_clearance_mm=shoulder,annular_support=annular,radial_allowance_mm=shift,waves=n,plate_gap_mm=h,thickness_mm=t,initial_amplitude_mm=(h-t)/2,nominal_precompression_mm=pre,
        radial_width_mm=ro-ri,mean_radius_mm=r,travel=dist,unilateral_N_mm3=ks,E_MPa=E,nu=nu,thin_beam_estimate_N_mm=C,
        symmetry_factor=2*n,nodes=len(grid),elements=len(el)//2,grid=[nt,nr,nz],steps=nsteps)
    return '\n'.join(lines)+'\n',params,np.array(gaps),np.array(diameters)
def run(tag,nt,nr,nz,**kw):
    text,k,rails,surface=make(nt,nr,nz,**kw)
    out=src/'构建/FEM'/('wave_'+str(tag));out.mkdir(exist_ok=True,parents=True)
    (out/'wave.inp').write_text(text)
    print(tag,k,flush=True)
    job=sp.run([ccx,'-i','wave'],cwd=out,text=True,capture_output=True)
    (out/'solve.log').write_text(job.stdout+job.stderr)
    if job.returncode or 'Job finished'not in job.stdout or '*ERROR'in job.stdout:
        print(job.stdout[-960:],job.stderr[-360:],flush=True)
        raise RuntimeError(tag)
    dat=(out/'wave.dat').read_text().lower()
    rows=[];up,gap,area,inner=rails.T;up=up.astype(bool)
    for sl in dat.split('total force (fx,fy,fz) for set low')[1:]:
        start=sl.split('total force')[0]
        time=float(start.splitlines()[0].split()[-1])
        bot=float(start.strip().split()[-1])
        top=float(sl.split('total force')[1].split('displacements')[0].strip().split()[-1])
        obs=sl.split('displacements')
        disp=np.array([float(line.split()[-1]) for line in obs[1].splitlines() if len(line.split())==4])
        xyz=np.array([list(map(float,line.split())) for line in obs[2].splitlines() if len(line.split())==4])
        assert np.array_equal(xyz[:,0],surface[:,0])
        rshift=np.linalg.norm(xyz[:,1:3]+surface[:,1:3],axis=1)-np.linalg.norm(surface[:,1:3],axis=1)
        assert len(disp)==len(gap)
        move=time*k['travel'];pen=np.maximum(np.where(up,move+disp,-disp)-gap,0.)
        rows.append([move,abs(top)*k['symmetry_factor'],abs(bot)*k['symmetry_factor'],abs(top+bot)*k['symmetry_factor'],pen.max(),
                     float(np.sum(area*pen*up)*k['unilateral_N_mm3']*k['symmetry_factor']),rshift.min(),rshift.max(),
                     float(np.sum(area*pen*inner)*k['unilateral_N_mm3']*k['symmetry_factor']),
                     float(xyz[0,3])])
    if not rows:raise RuntimeError('output format')
    cols='deflection_mm top_N bottom_N mismatch_N max_penetration_mm reconstructed_top_N min_radial_shift_mm max_radial_shift_mm core_share_N low_inner_dz_mm'.split()
    a=np.array(rows);a=np.vstack([np.zeros((1,a.shape[1])),a])
    np.savetxt(out/'load.csv',a,delimiter=',',header=','.join(cols),comments='',fmt='%.10g')
    seat=np.argmin(abs(a[:,0]-k['nominal_precompression_mm']))
    k.update(min_inner_clearance_mm=float(L['wave_ri']-L['hub_radius']+a[seat:,6].min()),min_outer_clearance_mm=float(config['shell']['grip']['pocket_r']-L['wave_ro']-a[seat:,7].max()),
       max_reaction_mismatch_N=float(a[:,3].max()),max_penetration_mm=float(a[:,4].max()),
       preload_N=float(np.interp(k['nominal_precompression_mm'],a[:,0],a[:,1])),peak_nominal_tooth_N=float(np.interp(k['nominal_precompression_mm']+L['height'],a[:,0],a[:,1])))
    (out/'params.json').write_text(json.dumps(k,indent=2))
    print(tag,'load',a[::max(1,len(a)//6),:2].round(5),k,flush=True)
    assert a[-1,0]>=k['travel']-.00001 and a[:,3].max()<.005 and min(k['min_inner_clearance_mm'],k['min_outer_clearance_mm'])>0
    return k,a
if __name__=='__main__':
    samples={'a':(16,3,1,40),'b':(28,4,1,64),'c':(44,7,2,80),'d':(64,9,2,104)}
    for s in sys.argv[1:]:
        tag=s.split('_')[0]
        t,r,z,k=samples[tag]
        clearance=(L['wave_low']-config['shell']['collar_z'][3]) if 'stop'in s else None
        run(s,t,r,z,nsteps=k,annular='rim'in s,shift=.19 if 'expanded' in s else 0.,shoulder=clearance,strict=('fine'in s))
