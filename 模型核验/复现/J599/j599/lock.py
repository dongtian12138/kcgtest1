"""Reference pawl, shoulder and screw mechanics, not an actuator model.
All resistance estimates use SI force and millimetre lever arms. No command inputs.
"""
import numpy as np,math
from .spec import config
from .helix import h
D=config['detent'];S=config['shell']
period=2*math.pi/D['teeth_per_row']
def profile(theta,row=0):
    """Radius of a loaded spherical follower centre on its polygon.
    Solve distance to each adjacent line segment or vertex = sphere radius.
    Returns radius, dr/dtheta and cos(angle of normal to radial direction).
    """
    th=np.atleast_1d(np.asarray(theta,float))
    alpha=(th-.5*period*row)%period
    dx=np.stack([np.cos(alpha),np.sin(alpha)],axis=-1)
    tang=np.stack([-dx[...,1],dx[...,0]],axis=-1)
    radius=np.full_like(alpha,-np.inf); derivative=np.zeros_like(radius);cr=np.zeros_like(radius)
    R=D['Rball']
    def select(a,cr0,ct0,valid):
        ok=(a>radius)&valid&(cr0>1.e-10)
        radius[ok]=a[ok];cr[ok]=cr0[ok]
        derivative[ok]=-a[ok]*ct0[ok]/cr0[ok]
    for i in range(-1,3):
        p=np.array([math.cos(i*period/2),math.sin(i*period/2)])*(D['Rpeak'] if i%2 else D['Rroot'])
        q=np.array([math.cos((i+1)*period/2),math.sin((i+1)*period/2)])*(D['Rroot'] if i%2 else D['Rpeak'])
        e=q-p;length=np.linalg.norm(e);e/=length
        n=np.array([e[1],-e[0]])
        cr0=dx@n;ct0=tang@n
        a=(R+p@n)/cr0;v=a*(dx@e)-p@e
        select(a,cr0,ct0,(v>=0)&(v<=length))
        v=-(tang@p)/R
        cr0=np.sqrt(np.maximum(0.,1-v*v))
        a=dx@p+R*cr0
        select(a,cr0,v,abs(v)<=1.)
    assert np.isfinite(radius).all()
    return radius,derivative,cr
def detent(theta,mu=None,spring=None):
    """Exact follower spring potential gradient and the two sliding thresholds.
    Tangential loads are solved with radial equilibrium incl. the friction angle,
    assuming individually guided, nonrolling followers. Torque to move, N mm.
    """
    if mu is None:mu=D['mu']
    if spring is None:spring=D['normal_k_N_per_mm']
    u,a,cw,ccw,fn=0.,0.,0.,0.,0.
    for row in range(D['rows']):
        r,der,cos=profile(theta,row)
        x=np.maximum(0.,r-D['Rball_relaxed'])
        f=D['balls_per_row']*spring*x
        u+=.5*f*x
        a+=f*der; fn+=f/cos
        slope=der/r
        # Follower moves with its guide, and may spin around the axis with the ring.
        # Rolling radius of the contact point in the tangent projection:
        ds=r/cos-D['Rball']
        cw+=f*der+mu*f*ds/(cos*(1-mu*slope))
        ccw+=f*der-mu*f*ds/(cos*(1+mu*slope))
    return dict(energy_Nmm=u,elastic_Nmm=a,forward_Nmm=cw,reverse_Nmm=ccw,total_normal_N=fn)
def thread_torque(load_N,mu=None,mu_b=None):
    """Quasistatic V-thread + annular thrust face, excluding anti-decoupling.
    Returns required tightening, loosening, collar component and ideal torque in N mm.
    """
    if mu is None:mu=D['thread_mu']
    if mu_b is None:mu_b=D['thrust_mu']
    r=.5*(config['thread']['internal_radius'][1]+config['thread']['external_radius'][1])
    t=h/r
    ft=mu*math.sqrt(1.+math.tan(math.pi/6)**2/(1.+t*t))
    upper,lower=S['collar_r'][0],S['nut_lip_r']
    r_mean=(2/3)*(upper**3-lower**3)/(upper**2-lower**2)
    thrust=load_N*r_mean*mu_b
    return dict(forward_Nmm=load_N*r*(t+ft)/(1-t*ft)+thrust,
                reverse_Nmm=load_N*r*(ft-t)/(1+t*ft)+thrust,
                thrust_Nmm=thrust,frictionless_Nmm=h*load_N)


def sliding_load(angle,omega,axial_speed,mu=None,spring=None):
    """Required wrench for combined axial slip and ring motion.

    Clockwise-positive angle, positive setback, N and N mm. The contact normal
    follows the polygon. Rolling is not allowed in this representative variant.
    At rest only the elastic contribution is returned. Use detent() for limits.
    """
    if mu is None:mu=D['mu']
    if spring is None:spring=D['normal_k_N_per_mm']
    x,w,v=np.broadcast_arrays(np.atleast_1d(angle),omega,axial_speed)
    T=0.;F=0.;power=0.;gradient=0.;normal=0.
    for row in range(D['rows']):
        r,der,cr=profile(x,row)
        force=D['balls_per_row']*spring*np.maximum(0.,r-D['Rball_relaxed'])
        ds=r/cr-D['Rball']
        speed=np.hypot(ds*w,v)
        norm=np.maximum(speed,1.e-30)
        q=ds*w/norm
        N=force/(cr*(1.-mu*q*der/r))
        normal+=N
        T+=force*der+mu*N*ds*q
        F+=mu*N*v/norm
        power+=mu*N*speed
        gradient+=force*der
    return dict(torque_Nmm=T,axial_N=F,dissipation_mW=power,elastic_Nmm=gradient,normal_N=normal)
