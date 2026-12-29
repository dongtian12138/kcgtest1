"""No screw joint, driver or loaded fit is needed to test this little plant."""
from j599.dynamics import *
from dataclasses import replace
out=data.parent/'验证/力学';out.mkdir(exist_ok=True,parents=True)
def kin(c,v):
    w=c.values()[31:];a,b,f,g=v
    return .5*(w[0]*a*a+w[1]*(a-b)**2+w[2]*f*f+w[3]*(a-b+g)**2)
def spring(y,cfg):
    v=np.loadtxt(data/'力学/spring.csv',delimiter=',',skiprows=1)
    x=cfg.pre+y
    if x<=0:return 0.
    q=np.r_[v[v[:,0]<x,0],x]
    return np.trapz(np.interp(q,v[:,0],v[:,1]),q)
def gauge_free():
    c=Setup(height=0,pre=0,gravity=0,mu_thread=0,mu_cam=0,mu_bearing=0,mu_shield=0)
    D=G.intervals(0.)[1][1]+.5*G.backlash
    q0=initial(c,D,0)
    u=np.zeros((81,7));v=np.array([0,0,.5,0])
    a=run(u,c,.001,128,q0=q0,v0=v)
    assert np.ptp(a.D)<1.e-9 and abs(a.theta[-1]-.040)<1.e-8 and not max(a.peak_thread)
    # Gravity alone on a free turn of the loaded flank, no angular actuation.
    c=replace(c,gravity=9.81)
    q=initial(c,D+.5*G.backlash,0)
    b=run(np.zeros((610,7)),c,.00010,50,q0=q)
    def measured(r,i,j):return 2*np.pi*(r.D[j]-r.setback[j]-r.D[i]+r.setback[i])/(r.theta[j]-r.theta[i])
    # Short transients include elastic indentation. Also estimate on a sweep
    # long enough that the elastic change is small relative to travel.
    first=measured(b,6,59)
    lead=measured(b,60,-1)
    assert abs(lead-7.62)<.006
    # Reverse normal load drives negative rotation from the other face.
    c=replace(c,gravity=-9.81)
    q=initial(c,D-.5*G.backlash,0)
    b=run(np.zeros((610,7)),c,.00010,50,q0=q)
    short_rev=measured(b,6,59)
    rev=measured(b,60,-1)
    assert abs(rev-7.62)<.006
    return dict(backlash_mm=G.backlash,free_theta_rad=a.theta[-1],free_axial_motion_mm=np.ptp(a.D),free_peak_thread_N=max(a.peak_thread),window_ms=[6.1,60.9],first_window_ms=[.7,6.],first_forward_mm=first,first_reverse_mm=short_rev,forward_gravity_lead_mm=lead,reverse_gravity_lead_mm=rev)
def no_input():
    values=[]
    for scale in (64,128,256):
        for f in (.02,.32,.66,.84,.95):
            c=Setup(phase=f*2*math.pi/L['count'],gravity=0.)
            q0=initial(c,5.,0.)
            a=run(np.zeros((126,7)),c,.0008,scale,q0=q0)
            initial_energy=spring(q0[3],c)
            end=spring(a.compression[-1],c)+kin(c,[a[x][-1]for x in ('v','v_gap','omega','v_cam')])
            centre=(mat['plug']['mass_g']+mat['rotating']['mass_g'])*a.D-mat['rotating']['mass_g']*a.setback+(.5*mat['wave']['mass_g']+mat['drive']['mass_g'])*a.compression
            drift=np.ptp(centre)/(mat['plug_total']['mass_g'])
            assert abs(a.input_work.sum())<1e-12 and end<=initial_energy+1.e-8 and drift<1.e-7
            values.append(dict(steps=scale,phase=f,start_U_Nmm=initial_energy,end_wave_U_plus_K_Nmm=end,unforced_com_drift_mm=drift,max_omega=max(abs(a.omega))))
    return values
if __name__=='__main__':
    a=dict(free=gauge_free(),isolated=no_input())
    print(a['free']);print('com',max(q['unforced_com_drift_mm']for q in a['isolated']))
    (out/'浮动与无驱动检查.json').write_text(json.dumps(a,indent=2))
