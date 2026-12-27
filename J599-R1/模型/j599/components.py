"""Local axial, key and bearing metrology. No hidden motion rule or target.
Units are mm, N, rad and N mm. These functions operate on supplied stations.
Use the mesh contact adaptor for a free ring. A full-load curve must not
be summed with contact models representing those same flexible parts.
"""
import numpy as np
import math
from .spec import config,data
from .lock import detent,thread_torque
from .gauge import Clearance
from .helix import P,h
S=config['shell'];G=config['detent']
curves={q:np.loadtxt(data/'力学'/('seal_'+q+'.csv'),delimiter=',',skiprows=1) for q in ('ring','lip')}
def seal(station,which='ring',G_MPa=1.0):
    """Quasistatic nominal cell or complete perimeter. Stiffness scales with G at fixed bulk/G."""
    f=curves[which]
    if G_MPa<=0:raise ValueError('positive shear modulus required')
    if station>f[-1,0]+1.e-8:raise ValueError('past the metal shoulder; use the hard-stop response')
    load,work=[np.interp(station,f[:,0],f[:,i],left=0.)*G_MPa for i in (1,2)]
    return dict(force_N=float(load),energy_Nmm=float(work))
def collar(D,setback,stroke=None):
    """Positive setback shifts ring aft. Gaps are signed geometric clearances."""
    if stroke is None:stroke=S['ring_free_travel']
    if stroke<0:raise ValueError('stroke must be nonnegative')
    return dict(stroke_mm=stroke,forward_gap_mm=setback,rear_gap_mm=stroke-setback,
                ring_effective_depth_mm=D-setback,
                seal_compression_mm=max(0.,D-S['seal_initial']),metal_gap_mm=S['shoulder']-D,
                red_band_cover_mm=D-setback-S['ring_front']-S['band_red'][1])
def seat_gaps(D,normal_xy=(0.,0.),n=48):
    """Distributed axial gaps with local plane coefficients; metre conversion is the caller's job."""
    q=2*np.pi*(np.arange(n)+.5)/n
    u=np.column_stack((np.cos(q),np.sin(q)))
    slope=u@np.asarray(normal_xy)
    # Full metal contact is on the face of the socket and shoulder, not at the gasket.
    return dict(gasket=S['seal_initial']-D+17.52*slope,shoulder=S['shoulder']-D+18.96*slope,angles=q)
def centered_keys(psi=0.,offset=(0.,0.)):
    """Functional cross-section support of cylindrical key edges against straight slot lands.
    For a small local yaw near N. Full CAD clash tests are authoritative at other angles.
    """
    t=np.radians(np.array(S['N_angles_deg'])+90)
    tangent=np.c_[-np.sin(t),np.cos(t)]
    radial=np.c_[np.cos(t),np.sin(t)]
    n=np.array(S['key_widths'])/2;w=np.array(S['slot_widths'])/2;R=S['Roverkey']
    at=np.sqrt(R*R-n*n)*np.sin(psi)+tangent@np.asarray(offset)
    span=n*np.cos(psi)
    return dict(left_mm=w+at-span,right_mm=w-at-span,over_key_mm=S['Rslot']-R-radial@np.asarray(offset),
                pilot_mm=S['Rsocket']-S['Rguide']-np.linalg.norm(offset))
def angular_slack(kw=None,sw=None,r=None):
    kw=np.array(S['key_widths'] if kw is None else kw)
    sw=np.array(S['slot_widths'] if sw is None else sw)
    if r is None:r=S['Roverkey']
    return np.degrees(np.arcsin(sw/(2*r))-np.arcsin(kw/(2*r)))
def static_effort(load_N,mu_thread,mu_thrust,theta_rad=0.,mu_pawl=None,spring=None):
    """Positive torque needed at slow speed. Load is an external independent gauge input."""
    z=thread_torque(load_N,mu_thread,mu_thrust);f=detent(theta_rad,mu=mu_pawl,spring=spring)
    return dict(tighten_Nm=(z['forward_Nmm']+f['forward_Nmm'])*.001,
                unseat_Nm=(z['reverse_Nmm']-f['reverse_Nmm'])*.001,
                screw_torque_Nm=(z['forward_Nmm']-z['thrust_Nmm'])*.001,
                bearing_torque_Nm=z['thrust_Nmm']*.001)

def shield_force(radial_squeeze):
    """One stationary EMI finger in a cylindrical bore and with a backing stop.
    Nonlinear elastic curve from CCX. The 0.36 mm endpoint is the table domain.
    """
    c=np.loadtxt(data/'力学'/'shield_radial.csv',delimiter=',',skiprows=1)
    if radial_squeeze>c[-1,0]+1.e-7:raise ValueError('outside the radial compression data')
    return float(np.interp(radial_squeeze,c[:,0],c[:,1],left=0.))
def contact_holding(leaf_normal_N,static_mu):
    """Static tangential interval on a straight contact land, not the breakaway force measured on hardware."""
    f=leaf_normal_N*static_mu
    return -f,f
