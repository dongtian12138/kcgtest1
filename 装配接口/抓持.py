"""Split into local convex *volumes* for MuJoCo mesh collisions.
Coordinates returned in the positively oriented plug (s points to the cable).
The CAD and camera meshes remain separate nonconvex surfaces.
"""
from pathlib import Path
import math,numpy as np
from scipy.spatial import ConvexHull
pi=np.pi
def rotate(P,a):
    c,s=np.cos(a),np.sin(a)
    return P@np.array([[c,s,0],[-s,c,0],[0.,0.,1.]])
def quad(z,r,a):
    a=np.atleast_1d(a)
    return np.column_stack(np.broadcast_arrays(r*np.cos(a),r*np.sin(a),z))
def convex(p):
    p=np.unique(np.ascontiguousarray(p).round(9),axis=0)
    return p[ConvexHull(p).vertices]
def barrel(lines,n=320):
    a=np.arange(n)*(2*pi/n)
    return convex(np.vstack([quad(z,r,a) for z,r in lines]))
def base(z0,z1,h,w):
    # One flat-ended radial prism per mouth. The space between adjacent
    # cheeks is occupied by the grip lobes. Inner faces stay inside the metal.
    return np.array([[x,y,z] for x in (21.,h) for y in (-w,w)for z in (z0,z1)])
def stepped_circle(R,z,H):
    a=np.arange(320)*pi/160
    r=np.minimum(R,H/np.cos((a+pi/8)%(pi/4)-pi/8))
    if R>H:
        face=np.arccos(H/R)
        if face<pi/8:
            g=(np.arange(8)[:,None]*pi/4+np.array([-face,face])[None,:]).ravel()
            a=np.r_[a,g];r=np.r_[r,g*0+R]
    return quad(z,r,a)
def te(S):
    u=S['grip'];p=u['cut_plane'];w=u['cut_width']/2;R=u['nose_radius']
    a=u['fillet_radius'];lo=S['ring_step'];e=u['front_chamfer_r'];ez=u['chamfer_front']
    zs=lo+math.sqrt(a*a-(R+a-math.hypot(p,w))**2)
    parts=[barrel([(S['ring_front'],R),(lo,R)])]
    corners=np.sort(np.r_[np.linspace(0.,np.arcsin((zs-lo)/a),11),np.arccos(1-(p-R)/a)])
    # Torus has increasing radius. One global convex hull bridges the recess at the nose.
    for j,k in zip(corners,corners[1:]):
        parts.append(convex(np.vstack([stepped_circle(R+a*(1-np.cos(t)),lo+a*np.sin(t),p) for t in (j,k)])))
    high=u['chamfer_rear']
    lobes=[]
    # Continuation from final toroidal transition through the two chamfers.
    for z,r in [(zs,math.hypot(p,w)),(ez,e),(u['full_diameter_from'],S['ring_out']),(u['full_diameter_to'],S['ring_out']),(high,e)]:
        h=np.arcsin(w/r)
        lobes.append(quad(z,r,np.linspace(h,pi/4-h,43)))
        th=np.arcsin(w/21.34)
        lobes.append(quad(z,21.34,[th,pi/4-th]))
    L=convex(np.vstack(lobes))
    for g in range(8):
        parts.append(rotate(base(zs,high,p,w),pi*g/4))
        parts.append(rotate(L,pi*g/4))
    parts.append(barrel([(high,u['retainer_r']),(S['ring_end'],u['retainer_r'])]))
    return parts

def j599(S,detail=12):
    u=S['grip'];p=u['flat_bottom'];w=u['flat_width']/2;R=u['nose_radius'];B=u['back_radius']
    z0=S['ring_front'];z1=S['ring_step'];z2=u['chamfer_end'];z3=u['ridge_end'];z4=u['chamfer_back']
    end=S['ring_end'];T=S['ring_out'];rr=T-u['flute_depth'];period=pi/4
    pitch=np.deg2rad(u['flute_pitch_deg']);low=pi/8-7*pitch;phase=np.deg2rad(u['slot_phase_deg'])
    beta=np.deg2rad(u['flute_opening_deg']/2)
    slope=T*np.sin(beta)/(T*np.cos(beta)-rr)
    def start(r):return z1+(r-R)*(z2-z1)/(T-R)
    def back(r):return z3+(T-r)*(z4-z3)/(T-B)
    zf=u['flat_end'];zc=zf-w;zs=start(math.hypot(p,w))
    parts=[barrel([(z0,R-.06),(z0+.06,R),(z1,R)])]
    for r0,r1 in zip((R,p),(p,math.hypot(p,w))):
        rad=np.linspace(r0,r1,7)
        parts.append(convex(np.vstack([rotate(stepped_circle(r,start(r),p),phase)for r in rad])))
    stats=[(zs,math.hypot(p,w)),(start(rr),rr),(z2,T),(z3,T),(back(rr),rr),(z4,B)]
    # A V cut is planar. Each convex land is bounded by two neighbouring grooves.
    def inner(z,r,k):
        a=low+k*pitch
        if r<=rr:return quad(z,r,[a,a+pitch/2,a+pitch])
        span=math.acos(slope*rr/(math.hypot(slope,1)*r))-math.atan(1/slope)
        return np.vstack([quad(z,rr,[a,a+pitch]),quad(z,r,[a+span,a+pitch/2,a+pitch-span])])
    o=convex(np.vstack([v for z,r in stats for v in [inner(z,r,0),quad(z,21.5,[low,low+pitch])]]))
    side=[]
    for z,r in stats:
        edge=math.asin(w/r);start_angle=math.asin(w/21.5)
        if r>rr:
            span=math.acos(slope*rr/(math.hypot(slope,1)*r))-math.atan(1/slope)
            assert edge<=low-span
            side.extend([quad(z,r,[edge,low-span]),quad(z,rr,[low])])
        else:side.append(quad(z,r,[edge,low]))
        side.append(quad(z,21.5,[start_angle,low]))
    obj=convex(np.vstack(side))
    # Rounded end of the flat. Approximate the circular boundary by sectors
    # whose sag is bounded analytically in the cutter's tangential/axial plane.
    def flare(a,b,stop):
        values=[]
        for angle in np.linspace(a,b,5):
            y=w*math.cos(angle);lo=zc+w*math.sin(angle)
            for z in sorted({lo,stop,max(lo,z3)}):
                r=np.interp(z,[z3,z4],[T,B])
                values.extend([(p,y,z),(math.sqrt(r*r-y*y),y,z)])
        return convex(values)
    ends=math.asin((z4-zc)/w)
    grid=np.linspace(0,ends,detail+1)
    fans=[flare(a,b,z4) for a,b in zip(grid,grid[1:])]
    grid=np.linspace(ends,pi/2,4)
    fans.extend(flare(a,b,zf) for a,b in zip(grid,grid[1:]))
    y=w*math.cos(ends)
    a=math.asin(y/B)
    cover=np.linspace(a,period-a,46)
    floor=np.arcsin(y/21.5)
    skirt=convex(np.vstack([q for z in [z4,zf] for q in [quad(z,B,cover),quad(z,21.5,[floor,period-floor])]]))
    for j in range(8):
        a=phase+j*period
        parts.append(rotate(base(zs,z4,p,w),a))
        parts.append(rotate(base(z4,zf,p,y),a))
        parts.append(rotate(skirt,a))
        for k in range(14):parts.append(rotate(o,a+k*pitch))
        for side in (+1,-1):
            parts.extend(rotate(v*[1,side,1],a)for v in [obj,*fans])
    parts.append(barrel([(zf,B),(end-.18,B),(end,B-.18)]))
    return parts

def intersection(parts,ang,z):
    # Batch radial ray, starting outside. Solve all convex halfspaces directly.
    dirs=np.c_[np.cos(ang),np.sin(ang),ang*0]
    out=[]
    for p in parts:
        eq=ConvexHull(p).equations
        centre=np.mean(p[:,:2],axis=0)
        if np.linalg.norm(centre)>14:
            act=dirs[:,:2]@centre>13.
        else:act=np.ones(len(ang),bool)
        # Use only near axial levels and rays aimed at this sector.
        stations=np.flatnonzero((z>=p[:,2].min()-1e-8)&(z<=p[:,2].max()+1e-8))
        out.append((eq,act,stations))
    R=np.zeros((len(z),len(ang)))
    for eq,active,stations in out:
        normals=eq[:,:3];limit=eq[:,3]
        for chunk in np.array_split(np.flatnonzero(active),max(1,int(sum(active)//192))):
            h=dirs[chunk]@normals.T
            draw=np.abs(h)>1e-12
            for j in stations:
                k=-limit-z[j]*normals[:,2]
                d=k/np.where(draw,h,1.)
                left=np.where(h< -1e-12,d,-np.inf).max(1)
                right=np.where(h>1e-12,d,np.inf).min(1)
                ok=(left<=right+1.e-7)&np.all(draw|(k>=-1e-7),axis=1)
                R[j,chunk]=np.maximum(R[j,chunk],np.where(ok,right,0.))
    return R
