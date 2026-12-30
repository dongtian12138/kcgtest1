"""Continuous traction across the common finite working flank.
No material parameter is inferred here. The discrete-load comparison uses
the same full shell, mounting constraints, nodes and total normal pressure.
"""
from pathlib import Path
import numpy as np,sys,math,json
from load import boundaries
home=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(home/'J599-S3/模型'))
from j599.helix import pair,h,P,TAN
from j599 import dynamics as dyn
def footprint(case,component,spacing=.16,nr=14):
    a,b=pair()
    d=dyn.S['shoulder']+h*math.radians(case['angle_after_engagement_deg']-360.)
    assert abs(d-case['depth_mm']-.002)<1.e-8
    phi=dyn.start_angle()+math.radians(case['angle_after_engagement_deg'])
    start=max(a.minor,b.minor);stop=min(a.major,b.major)
    x,w=np.polynomial.legendre.leggauss(nr)
    p=[];forces=[];areas=[]
    for r,wi in zip(.5*(stop+start+x*(stop-start)),.5*w*(stop-start)):
        lo=max(a.zlo(r),b.zlo(r)-d);hi=min(a.zhi(r,-a.width(r)),b.zhi(r,b.width(r))-d)
        if hi<=lo:continue
        # ds = r/h * sqrt(1 + w'(r)^2 + (h/r)^2) dr dz.
        points=max(4,math.ceil((hi-lo)*r/(h*spacing)))
        z=lo+(hi-lo)*(np.arange(points)+.5)/points
        for j in range(3):
            theta=(z+a.width(r)-a.phase)/h + math.tau*j/3
            turns=(z+d-b.width(r)-b.phase-h*(theta+phi))/P
            assert abs(turns-turns.round()).max()<1.e-8
            if component.startswith('P'):
                theta=theta+phi;zz=z+d;sign=1.
            else:zz=z;sign=-1.
            cs=np.cos(theta);sn=np.sin(theta)
            n=np.c_[cs/TAN-sn*h/r,sn/TAN+cs*h/r,-np.ones(len(cs))]
            p.append(np.c_[r*cs,r*sn,zz])
            a0=wi*(hi-lo)/points*r/h
            forces.append(sign*a0*n)
            areas.append(a0*np.linalg.norm(n,axis=1))
    A=np.sum(np.concatenate(areas));Q=np.vstack(p);F=np.vstack(forces)/A
    assert abs(np.linalg.norm(F,axis=1).sum()-1)<1.e-10
    assert np.linalg.norm(F.sum(0)[:2])<1.e-10 and abs(np.cross(Q,F).sum(0)[2]+h*F.sum(0)[2])<1.e-10
    return Q,F,float(A)
def distribution(p,t,f,k,te,case,spacing=.16,nr=14):
    import igl
    if k.startswith('S'):hold=boundaries(k,p,'remote',te)
    else:
        r=np.linalg.norm(p[:,:2],axis=1);z=p[:,2]
        hold=(r<21.49)&(abs(z-15.115)<.002)if te else (r<19.35)&(z>15.94)&(z<16.81)
    sites,q,area=footprint(case,k,spacing,nr)
    tri=p[f[:,:3]];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    n/=np.linalg.norm(n,axis=1)[:,None]
    center=tri.mean(1);rad=np.linalg.norm(center[:,:2],axis=1)
    radial=(n[:,:2]*center[:,:2]).sum(1)/np.maximum(rad,1.e-6)
    sign=1. if k.startswith('P')else-1.
    use=(sign*n[:,2]>.65)&(sign*radial<-.30)&(rad>19.)&(rad<21.5)
    faces=f[use];normal=n[use]
    sq,idx,point=igl.point_mesh_squared_distance(np.ascontiguousarray(sites),np.ascontiguousarray(p),np.ascontiguousarray(faces[:,:3],dtype='i4'))
    other=np.einsum('ij,ij->i',-normal[idx],q)/np.linalg.norm(q,axis=1)
    corners=p[faces[idx,:3]];a=corners[:,0];u=corners[:,1]-a;v=corners[:,2]-a;t=point-a
    def dot(x,y):return np.einsum('ij,ij->i',x,y)
    uu=dot(u,u);uv=dot(u,v);vv=dot(v,v);tu=dot(t,u);tv=dot(t,v)
    det=uu*vv-uv*uv
    second=(vv*tu-uv*tv)/det;third=(uu*tv-uv*tu)/det
    w=np.c_[1-second-third,second,third]
    assert w.min()>-1.e-6 and w.max()<1.+1.e-6
    shape=np.c_[w*(2*w-1),4*w*w[:,[1,2,0]]]
    F=np.zeros(p.shape)
    np.add.at(F,faces[idx],q[:,None,:]*shape[:,:,None])
    assert np.allclose(q.sum(0),F.sum(0),atol=1.e-10,rtol=0.)
    assert np.max(abs(F[hold]))<1.e-12 and hold.sum()>10
    moment=np.cross(p,F).sum(0)
    diff=np.linalg.norm(moment-np.cross(sites,q).sum(0))
    info=dict(mode='entire common area',net_N=F.sum(0).tolist(),moment_Nmm=moment.tolist(),fixed=int(hold.sum()),
     nominal_area_mm2=area,quadrature_points=len(q),integration_spacing_mm=spacing,radial_count=nr,
     projection_max_mm=float(np.sqrt(sq.max())),projection_mean_mm=float(np.sqrt(sq).mean()),
     minimum_direction_cosine=float(other.min()),moment_defect_Nmm=float(diff))
    return F,hold,info
if __name__=='__main__':
    from quadratic import elevate
    import argparse
    g=argparse.ArgumentParser(description=__doc__);g.add_argument('directory',type=Path)
    args=g.parse_args();root=args.directory;cases=json.loads((root/'work.json').read_text());result=[]
    for code in ('J599','TE'):
        for level in ('medium','fine'):
            for k in ('S20_housing','P26_coupling_ring'):
                file=root/('te'if code=='TE'else'.')/level/(k+'.npz');m=np.load(file)
                Pts,E,G=elevate(m['p'],m['e'],m['f'])
                for i,c in enumerate(cases):
                    a,b,info=distribution(Pts,E,G,k,code=='TE',c)
                    f0,_,more=distribution(Pts,E,G,k,code=='TE',c,.080,28)
                    rel=np.linalg.norm(a-f0)/np.linalg.norm(f0)
                    print(code,level,k,i,round(info['nominal_area_mm2'],2),'max, mean mm %.6g %.6g cos %.6g moment %.6g rel %.6g'%(info['projection_max_mm'],info['projection_mean_mm'],info['minimum_direction_cosine'],info['moment_defect_Nmm'],rel),flush=True)
                    result.append(dict(model=code,level=level,component=k,angle=c['angle_after_engagement_deg'],relative_nodal_load_change=rel,first=info,dense=more))
    (root/'quadrature.json').write_text(json.dumps(result,indent=2)+'\n')
