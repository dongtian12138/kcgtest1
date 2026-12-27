"""Unilateral friction and torque benchmark. Compare a true spiral contact to virtual work.
There is no axial set point in the dynamic code and no robot in the fixture."""
from 两自由度 import *
def prediction(mu,load,T,R):
    # For a right-hand flank slope r*z' = h, 60 degree included profile.
    # Unit axial resisting load. Exact 3D surface normal incl. helix angle.
    tan=h/R
    mu_eff=mu*math.sqrt(1.+1./(3.*(1.+tan*tan)))
    arm=R*(tan+mu_eff)/(1.-tan*mu_eff)
    kg=mass['mass_g']*.001;J=mass['I_com_kg_mm2'][2][2]
    ext=1000*(T+arm*(load+kg*9.81))
    return ext/(J+kg*h*arm)
def main():
    g=Clearance()
    # Fixed before comparison; includes two additional initial angular registrations.
    lib=compile_lib('ring_benchmark',root/'程序/两自由度.cpp')
    info=[]
    for grid,hz,n,angles in [(.50,7680,-5,[6.031,17.938,69.293]),(.50,15360,-5,[17.938]),(.50,7680,-1,[17.938]),(.25,7680,-5,[17.938])]:
        plans=[];steps=hz*3//320 # the same 9.375 ms
        for angle in angles:
            psi=math.radians(angle);low,high=g.intervals(psi)[2][0],g.intervals(psi)[1][1]
            assert abs(low-high-g.backlash)<1.e-7
            plans.append([high+.00045,psi,0.,0.,.12,n,hz,-2.36,20.,1.])
        q=run(lib,plans,steps,grid)
        for i,p in enumerate(plans):
            a=q[q.case==i];end=a.iloc[-1];late=a[a.t>0.00475]
            obs=float(np.polyfit(late.t,late.spin_rad_s,1)[0])
            lead=float(np.polyfit(late.theta,late.D_mm,1)[0]*math.tau)
            a1,a2=[prediction(p[4],p[7],p[8],R) for R in (g.b.minor,g.a.major)]
            report=dict(step_deg=grid,hz=hz,refine=n,phase_deg=angles[i],turned_deg=math.degrees(end.turned_rad),
                        depth_delta_um=end.travel_mm*1.e3,fit_lead_mm=lead,abs_lead_error_um=1000*abs(lead-LEAD),
                        measured_alpha_rad_s2=obs,quasistatic_alpha_range=sorted([a1,a2]),misses=end.misses,
                        work_lost_Nmm=end.loss_Nmm,maximum_um=end.max_um,n_substeps=int(end.n),
                        linear_momentum_residual_Ns=end.momentum_error_Ns,angular_residual_Nmms=end.angular_error_Nmms)
            print(grid,hz,n,angles[i],report['turned_deg'],lead,round(obs,2),round(a1,2),round(a2,2),int(end.n),flush=True)
            info.append(report)
            assert end.misses==0. and end.loss_Nmm>=0. and end.angular_error_Nmms<1.e-7 and end.momentum_error_Ns<1.e-8
        (dst/'转环加密.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':main()
