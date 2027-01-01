"""Experimental boundary conditions, set before observation. SI except radius_mm."""
import os
import numpy as np
SIZE=1280
N=32
STRIDE=240
HEADER=394550.
def settings():
    key=os.getenv("F_LAYOUT","assist")
    spec=dict(name=key,kg_m=.255,GJ_Nm2=.012,bend_scale=1.,terminal_kg=.025,
              counterweight=1.,return_N_m=.08,drag_Ns_m=.035,return_Nm_rad=.015,radius_mm=6.,
              boot_bend_Nm_rad=5.,boot_roll_Nm_rad=.50,boot_N_m=25000.,boot_Ns_m=6.)
    variants=dict(assist={},unassisted=dict(counterweight=0.,return_N_m=0.,return_Nm_rad=0.),
        fixed=dict(return_N_m=4.,return_Nm_rad=.15),soft=dict(bend_scale=.5,GJ_Nm2=.003),
        stiff=dict(bend_scale=2.,GJ_Nm2=.048),mass=dict(kg_m=.28),free=dict(return_N_m=0.,return_Nm_rad=0.))
    spec.update(variants[key])
    spec.update(fan_radius_mm=15.,fan_length_mm=25.,fan_surplus_kg=.0015)
    if os.environ.get("F_CORES","32")=="32":
        # Same load-bearing carrier and elastic return; a lighter jumper,
        # tighter boot and lower section stiffness. See the wiring manifest.
        spec.update(kg_m=.067 if key!='mass' else .0715,radius_mm=3.5,fan_radius_mm=8.2,
                    fan_surplus_kg=.00040,boot_bend_Nm_rad=.625,boot_roll_Nm_rad=.0625,
                    boot_N_m=8500.,boot_Ns_m=2.)
        spec['GJ_Nm2']*=.125;spec['bend_scale']*=.125
    return spec
def state(s):
    a=np.zeros(SIZE)
    a[5]=1.e5
    a[40]=int(os.environ.get("F_CORES","32"))
    a[22:40]=[HEADER,np.radians(s.lead_deg),*list(settings().values())[1:]]
    return a
def nodes(a):
    assert a.shape in ((SIZE,),(768,)) and a[22]==HEADER and a[54]
    n=16 if a.size==768 else N
    q=a[96:96+n*32].reshape(n,32)
    l=np.repeat(np.r_[np.full(6,.025),np.full(10,.04)],n//16)/(n//16)
    return np.cumsum(np.vstack((a[44:47],l[:,None]*q[:,[2,5,8]])),axis=0)*1.e3
def occluder(y,n=24):
    """Produce a world-space optical tube from current material frames."""
    from .rays import Mesh
    x=nodes(y)
    q=y[96:96+N*32].reshape(N,32)[:,:9].reshape(N,3,3)
    m=q[1:]+q[:-1]
    U,_,V=np.linalg.svd(m)
    Q=np.concatenate((q[:1],U@V,q[-1:]))
    # Distal conductors fan out over the actual back face. Rings in the
    # first 25 mm follow the same smooth taper used for clearance.
    u=np.linspace(.30 if int(y[40])==32 else 0.,1.,17)[:-1]
    rings=N//16
    j=(u*rings).astype(int)
    axis=np.vstack((x[j]+(u*rings-j)[:,None]*(x[j+1]-x[j]),x[rings:]))
    R=np.concatenate((q[j],Q[rings:]))
    radius=np.r_[y[32]+(y[37]-y[32])*(1-u*u*(3-2*u)),np.full(len(x)-rings,y[32])]
    x=axis;Q=R
    a=2*np.pi*np.arange(n)/n
    verts=x[:,None]+radius[:,None,None]*(Q[:,None,:,0]*np.cos(a)[:,None]+Q[:,None,:,1]*np.sin(a)[:,None])
    i=np.arange(n*(len(x)-1))
    j=i+1-n*(i%n==n-1)
    faces=np.vstack((np.c_[i,j,i+n],np.c_[i+n,j,j+n]))
    verts=verts.reshape(-1,3)
    if int(y[40])==32:
        wires,tri=exposed(y)
        # Short shoulder of the opaque boot, at s=7.5 mm.
        rim=np.arange(1,n-1)
        caps=np.c_[np.zeros(len(rim),int),rim+1,rim]
        faces=np.vstack((faces,caps,tri+len(verts)));verts=np.vstack((verts,wires))
    return Mesh(verts,faces)

def exposed(w):
    # Partial wiring: the rear seal is not a solid white cone. Use one
    # occluder per insulated conductor until they enter the dark boot.
    from .rays import Mesh
    from pathlib import Path
    import json
    spec=json.loads((Path(__file__).resolve().parents[1]/'data/wiring.json').read_text())
    m=np.asarray(spec['wired_xy_mm'])
    assert len(m)==int(w[40])==32
    x=nodes(w)
    axes=w[96:96+N*32].reshape(N,32)[:,:9].reshape(N,3,3)
    v=w[11:20].reshape(3,3)@np.diag([-1.,1.,-1.])
    # Project measured wire centres into the actual, bending material frame.
    e=m@v[:,:2].T@axes[0,:,:2]
    n=10
    d=np.arange(n)*2*np.pi/n
    s=np.linspace(-.4,9.0,9)
    u=np.clip(s/25.,0.,1.)
    shrink=1.-.64*u*u*(3.-2.*u)
    centre=x[0]+s[:,None]*axes[0,:,2]
    lateral=e@axes[0,:,:2].T
    centerlines=centre[None,:,:]+shrink[None,:,None]*lateral[:,None,:]
    ring=.4064*(np.cos(d)[:,None]*axes[0,:,0]+np.sin(d)[:,None]*axes[0,:,1])
    verts=centerlines[:,:,None]+ring[None,None,:,:]
    a=np.arange((len(s)-1)*n)
    b=a+1-(a%n==n-1)*n
    f=np.vstack((np.c_[a,b,a+n],np.c_[a+n,b,b+n]))
    columns=(f[None]+(np.arange(len(m))*len(s)*n)[:,None,None]).reshape(-1,3)
    return verts.reshape(-1,3),columns
