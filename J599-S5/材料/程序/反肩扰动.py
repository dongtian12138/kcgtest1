"""Local L10 re-equilibration near the negative peak. No loading path for
the modified profiles is implied. A missing warm start is not silently replaced.
"""
from 材料参数 import *
from 轴对称 import Solid,closest
if os.environ.get('LIP_ACCELERATE')=='1':
    from 轴对称加速 import Fast as Solid
import time
def fillet(z,rho):
    # Round only the rear edge of the entry plate. 32 chords per quarter.
    # This is a geometry sensitivity, not a supplier dimension.
    old=z.cut
    R=B['bore_d']/2;h=B['cup_entry']
    assert np.allclose(old[2],[R,-h]) and 0<rho<min(.15,B['cup_entry']-1.16305)
    a=R+rho;b=-h+rho
    t=np.linspace(-.5*np.pi,-np.pi,33)
    z.cut=np.vstack([old[:2],np.c_[a+rho*np.cos(t),b+rho*np.sin(t)],old[3:]])
    prev=z.inside
    def inside(p,D):
        x=p[:,0]-a;y=p[:,1]-b-D
        # Use the actual piecewise linear boundary, not a circular classifier on a polygon.
        # Tangent support lines bound the retained material in the rounded quarter.
        keep=np.ones(len(p),dtype=bool)
        for alpha in (t[:-1]+t[1:])*.5:
            keep&=x*math.cos(alpha)+y*math.sin(alpha)<rho*math.cos(np.pi/128)
        return prev(p,D)&keep
    z.inside=inside
def check(name,kp=12000.,edge='fixed',rho=0.):
    warm=np.load(root/'输入/唇口_empty.npz',allow_pickle=False)
    xx=warm['x'];D=warm['curve'][int(warm['index']),0]
    z=Solid('lip',10,kp=kp,beta=.25,vol_log=True,edge=edge)
    t0=time.monotonic()
    if rho:fillet(z,rho)
    ceiling=int(os.environ.get('LIP_LOCAL_ITERATIONS','200'))
    x,a=z.solve(xx,D,maxiter=ceiling)
    dep,n,corner=closest(z.T@x,z.cut,z.inside,D)
    f=dep*n[:,1]*z.kp*z.cw*128
    u=dict(case=name,kp=kp,edge=edge,solver_budget=ceiling,rounding_mm=rho,iterations=a['iter'],D_mm=D,net_N=128*a['force_N'],
           rear_axial_N=float(f[f<0].sum()),front_axial_N=float(f[f>0].sum()),
           loaded_rear_count=int((f< -1.e-8).sum()),max_penetration_um=a['max_pen_mm']*1000,
           min_J=a['min_J'],max_J=a['max_J'],residual_N=a['residual_N'],peak_rearrangement_mm=float(abs(x-xx).max()))
    print(name,'s',round(time.monotonic()-t0,2),u,flush=True)
    dump(result/('反肩扰动_'+name+'.json'),u)
if __name__=='__main__':
    import sys
    for k in sys.argv[1:]:
        if k=='free':check(k,edge='free')
        elif k.startswith('R'):check(k,rho=int(k[1:])*.001)
        else:check(k,kp=float(k))
