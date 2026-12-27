"""Independent load and sign checks on the holder only. Uses the released ring_contact.hpp unchanged."""
from 转动复核 import *
import hashlib
def main():
    lib=compile_lib('audit_moment',root/'程序/两自由度.cpp')
    tool=Clearance()
    hz=7680;steps=64
    cases=[];q=[]
    # Alter flank, registration, applied torque and axial load independently of the previous sample.
    settings=[(13.93,.09,1.36,15.),(102.61,.14,2.7,24.),(41.73,.21,1.60,23.),(86.34,.17,1.94,28.)]
    grav_N=mass['mass_g']*.00981
    for phi,mu,load,T in settings:
        psi=math.radians(phi)
        for sign in [1,-1]:
            slot=tool.intervals(psi)
            z=slot[1][1]+.00038 if sign>0 else slot[2][0]-.00038
            p=[z,psi,0.,0.,mu,-5,hz,-load*sign-grav_N,sign*T,1.]
            q.append(p)
            cases.append([phi,sign,mu,load,T])
    f=dst/'转环验证设计.json'
    files=[*(data/'力学/mesh').glob('*.hpp'),data/'表面/threads_0.50.bin',root/'程序/两自由度.cpp',Path(__file__)]
    definition=dict(frames=steps,inputs=q,condition=cases,source={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(files)})
    if f.exists():assert json.loads(f.read_text())==definition,'reference conditions changed'
    else:f.write_text(json.dumps(definition,indent=2))
    samples=run(lib,q,steps)
    scores=[]
    for i,(phi,sign,mu,load,T) in enumerate(cases):
        a=samples[samples.case==i];late=a[a.t>=.00425]
        alpha=float(sign*np.polyfit(late.t,late.spin_rad_s,1)[0])
        c,d=sorted(prediction(mu,-load-grav_N,T,r) for r in (tool.b.minor,tool.a.major))
        pitch=2*math.pi*np.polyfit(late.theta,late.D_mm,1)[0]
        scores.append(dict(deg=phi,signed=sign,mu=mu,external_axial_magnitude_N=load,torque_magnitude_Nmm=T,
          alpha=alpha,ideal_min_rad_s2=c,ideal_max_rad_s2=d,turn_deg=math.degrees(a.turned_rad.iloc[-1]),
          advance_um=1000*a.travel_mm.iloc[-1],lead_from_local_slope_mm=pitch,lead_diff_um=1000*(pitch-LEAD),
          missing=a.misses.max(),end_balance_Nmms=a.angular_error_Nmms.max(),peak_um=a.max_um.max(),
          loss_mJ=a.loss_Nmm.iloc[-1]))
    c=pd.DataFrame(scores)
    c.to_csv(dst/'转环留出复核.csv',index=False)
    samples.to_csv(dst/'转环留出时序.csv',index=False)
    print(c[['deg','signed','alpha','ideal_min_rad_s2','ideal_max_rad_s2','turn_deg','lead_from_local_slope_mm','missing','loss_mJ']].round(5).to_string(index=False),flush=True)
    assert c.missing.max()==0 and c.end_balance_Nmms.max()<1e-7 and c.loss_mJ.min()>=0
    assert all(c.signed*c.turn_deg>0) and c.lead_diff_um.abs().max()<76.2
if __name__=='__main__':main()

