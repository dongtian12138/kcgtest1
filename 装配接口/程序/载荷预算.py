"""Slow, on-axis load budget before first metal contact. No controller or acceptance rule.
The ideal Coulomb estimate does not include positive keying to a flute or flat.
"""
from pathlib import Path
import sys,json,numpy as np,csv,math
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
from 接口几何 import read,Model
out=base/'验证/慢速载荷';out.mkdir(exist_ok=True)
def put(f,items):
    with f.open('w',encoding='utf-8-sig')as fp:
        x=csv.DictWriter(fp,fieldnames=list(items[0]),lineterminator='\n');x.writeheader();x.writerows(items)
def envelope(Z,D):
    src=Z.model/'力学';B=Z.B;S=Z.S;L=Z.L
    get=lambda k:np.loadtxt(src/(k+'.csv'),skiprows=1,delimiter=',')
    def val(k,j):
        v=get(k)
        return np.interp(D,v[:,0],v[:,j],left=0.)
    lip=B['count']*val('lip_'+Z.tag,1)
    annulus=val('seal_ring',1)
    radial=val('shield',2)
    emi_ramp=val('shield',3)
    metal=Z.npairs*(val('pin',2)+val('pin',5))
    r0=Z.L['collar_radius']if Z.te else .5*(S['nut_lip_r']+S['collar_r'][0])
    if Z.te:
        period=get('ratchet')[:-1,:];clutch=period[:,3]+period[:,4];pre=np.zeros(len(clutch))
    else:
        u=np.arange(4096)/4096.
        start=Z.L['broad_fraction'];high=L['height'];period=2*np.pi/L['count']
        w=get('spring');r=read(src/'washer.json')
        lift=.55+high*np.minimum(u/start,(1.-u)/(1.-start))
        f=np.interp(lift,w[:,0],w[:,1]);z=np.interp(lift,w[:,0],w[:,9])
        fr=r['k_N_mm']*np.maximum(0.,-r['clearance_mm']-z)
        K=np.interp(lift,w[:,0],np.gradient(w[:,9],w[:,0]))
        pre=f-fr*(1.+K)
        rho=.5*(L['face_ri']+L['face_ro'])
        t=high/(rho*period)*np.where(u<start,1./start,-1./(1.-start))
        clutch=(f-fr*K)*rho*(t+.16)/(1.-.16*t)
    a=.08*r0
    # Do not add another thread load for the washer: it acts inside the pair.
    lock=clutch+pre*a
    r=Z.spec['thread'];lever=(r['external_radius'][1]+r['internal_radius'][1])*.5
    H=r['lead']/(2*np.pi)
    ref=0.45;R=S['ring_out']
    weight=9.81*.001*(Z.core['mass_g']+Z.ring['mass_g'])
    boss=9.81*.001*Z.core['mass_g']
    output=[];summaries=[]
    for G in (.6,1.,1.4):
        for mu in (.08,.12,.20):
            slope=mu/np.cos(np.deg2rad(.5*r['included_angle_deg']))
            k=(H+lever*slope)/(1.-H/lever*slope)
            push=G*(lip+annulus)+metal+emi_ramp+.10*radial
            couple=np.maximum(0.,push-weight)*k+np.maximum(0.,push-boss)*a
            typ=couple+np.mean(lock);worst=couple+np.max(lock)
            upper=np.maximum(0.,worst)
            # The stationary Cauchy optimum with grip axial force P occurs within
            # the raising branch. Outside it, retain the unloaded thread boundary.
            pstar=np.clip(upper*k/(R*R+k*k),0.,np.maximum(0.,push-weight))
            needed=np.hypot((upper-k*pstar)/R,pstar)/(3.*ref)
            mask=(D>=14.0)
            j=np.argmax(np.where(mask,upper,-1.))
            summaries.append(dict(model=Z.variant,G_MPa=G,mu_thread=mu,mu_finger=ref,axial_k_mm=k,collar_k_mm=a,
                peak_at_mm=D[j],axial_at_peak_N=push[j],effort_at_mean_lock_Nm=typ[j]*.001,
                effort_at_peak_lock_Nm=upper[j]*.001,axial_share_ideal_N=pstar[j],per_finger_pure_rotation_N=upper[j]/(R*ref*3),
                per_finger_optimal_axial_N=needed[j],Fz_before_shoulder_N=push[-1],effort_before_shoulder_mean_Nm=typ[-1]*.001))
            if G==1. and mu==.12:
                for i,d in enumerate(D):
                    output.append(dict(model=Z.variant,mm=d,ring_N=annulus[i],bosses_N=lip[i],terminals_N=metal[i],
                        EMI_N=.10*radial[i]+emi_ramp[i],axial_N=push[i],T_screw_Nmm=max(0.,push[i]-weight)*k,
                        T_bearing_excl_spring_Nmm=max(0.,push[i]-boss)*a,lock_with_washer_min_Nmm=min(lock),
                        lock_with_washer_mean_Nmm=np.mean(lock),lock_with_washer_max_Nmm=max(lock),
                        effort_at_mean_lock_Nm=typ[i]*.001,effort_at_peak_lock_Nm=upper[i]*.001,
                        per_finger_pure_rotation_N=upper[i]/(R*ref*3),per_finger_optimal_axial_N=needed[i]))
    return summaries,output
if __name__=='__main__':
    sample='--sample' in sys.argv
    if sample:out=base/'验证/三次/慢速载荷';out.mkdir(parents=True,exist_ok=True)
    cases=[]
    for k in ['A','B','C','TE']:
        z=Model(k,sample and k!='TE')
        D=np.unique(np.r_[np.linspace(10.,z.S['shoulder'],1251),14.605,14.623526162972,14.638254899983,14.65,14.68,14.7,14.80,14.90])
        r,p=envelope(z,D)
        print(k,[(v['G_MPa'],round(v['peak_at_mm'],4),round(v['effort_at_peak_lock_Nm'],3),round(v['per_finger_pure_rotation_N'],2))for v in r[1::3]])
        cases.extend(r);put(out/(k+'.csv'),p)
    put(out/'边界对照.csv',cases)
