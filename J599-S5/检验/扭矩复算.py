"""Offline pressure and torque accounting; no fit to robot success.
Mean pitch diameter, single equivalent loaded flank, uniform annular pressure.
Use as a dimensional and two-force sanity check only. No acceleration, keys,
preload past first metal contact, tilt, collar eccentricity or breakaway."""
from pathlib import Path
import math,json,csv,hashlib,argparse
import numpy as np
root=Path(__file__).resolve().parents[1];v=root/'验证'
def read(f):return json.loads(f.read_text())
def table(f):
 with f.open(encoding='utf-8-sig')as stream:return list(csv.DictReader(stream))
def save(p,q):p.write_text(json.dumps(q,indent=2,ensure_ascii=False,default=float,allow_nan=False)+'\n')
def export(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='')as fo:
    w=csv.DictWriter(fo,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def main(dest):
 s=read(root/'模型/spec.json')
 dest.mkdir(exist_ok=True,parents=True)
 t=s['thread'];r=.5*(t['external_radius'][1]+t['internal_radius'][1]);beta=math.radians(t['included_angle_deg']/2)
 lead=t['lead'];tan_l=lead/(2*math.pi*r);cosn=math.cos(math.atan(math.cos(math.atan(tan_l))*math.tan(beta)))
 ri=s['shell']['nut_lip_r'];ro=s['shell']['collar_r'][0]
 rb=2/3*(ro**3-ri**3)/(ro**2-ri**2)
 def arms(mu,mb):
    rho=mu/cosn
    return r*(tan_l+rho)/(1-tan_l*rho),mb*rb,r*(rho-tan_l)/(1+tan_l*rho)
 a,b,rel=arms(s['mechanics']['mu_thread'],s['mechanics']['mu_bearing'])
 basis=dict(pitch_mean_r_mm=r,lead_mm=lead,helix_deg=math.degrees(math.atan(tan_l)),
    normal_half_angle_deg=math.degrees(math.acos(cosn)),front_mean_r_mm=rb,
    thread_arm_mm=a,front_arm_mm=b,overall_arm_mm=a+b,
    axial_force_if_1Nm_N=1000/(a+b),lead_only_arm_mm=lead/(2*math.pi),
    lowering_thread_arm_if_reversing_same_load_mm=rel,
    nominal_flank_gap_mm=2*(t['internal_radius'][1]-t['external_radius'][1])*math.tan(beta),
    stop_D_mm=s['shell']['shoulder'],annulus_compression_mm=s['shell']['shoulder']-s['shell']['seal_initial'],
    free_travel_mm=s['shell']['ring_free_travel'],front_path_mm=t['internal_radius'][0]-ro,
    independent_inner_min_path_mm=t['DD_in']['minor'][0]*12.7-ro,
    bearing_width_mm=ro-ri,maximum_R_if_min_clearance_0_14_all_DD_mm=t['DD_in']['minor'][0]*12.7-.14)
 mids=[];profiles=[];components=[];limits=[]
 for k in 'ABC':
    g=read(v/'插芯'/(k+'_插芯.json'))['tests'][0]
    df=np.loadtxt(v/'插芯'/(k+'_插芯.csv'),delimiter=',',skiprows=1)
    force=g['end_total_N']
    assert abs(g['end_shield_N']+g['end_seal_N']+g['end_pin_N']-force)<1.e-7
    assert abs(df[-1,0]-basis['stop_D_mm'])<1e-7
    assert abs(df[-1,5]-force)<1.e-6
    vals=[g['end_table_annulus'],g['end_table_lip'],g['end_shield_N'],g['end_pin_N']]
    for name,j in zip(['周边密封','孔周胶唇','屏蔽簧片','针簧摩擦','合力'],vals+[force]):
        components.append(dict(case=k,component=name,axial_N=j,thread_Nm=.001*j*a,front_Nm=.001*j*b,equivalent_Nm=.001*j*(a+b)))
    total=force*(a+b)*.001
    ref=read(v/'同轴'/(k+'_同轴.json'));est=ref['preseat_peak_Nm']
    mids.append(dict(case=k,diameter_mm=2*r,force_N=force,thread_Nm=force*a*.001,front_Nm=force*b*.001,sum_Nm=total,coax_before_stop_Nm=est,delta_coax_percent=100*(total-est)/est))
    for r1 in df:
        profiles.append(dict(case=k,depth_mm=r1[0],load_N=r1[5],thread_Nm=r1[5]*a*.001,front_Nm=r1[5]*b*.001,total_Nm=r1[5]*(a+b)*.001))
    for mt,mb in [(s['mechanics']['mu_thread'],s['mechanics']['mu_bearing']),(.10,.10),(.20,.10),(.12,.08),(.12,.16),(.10,.08),(.20,.16)]:
        at,ab,_=arms(mt,mb);u=.001*force*(at+ab)
        limits.append(dict(case=k,mu_thread=mt,mu_front=mb,load_N=force,arm_mm=at+ab,equivalent_Nm=u,normal_per_finger_N=u*1.e3/(3*s['shell']['ring_out']*s['mechanics']['mu_pad_nominal'])))
 for i in range(3):assert abs(sum(j['axial_N']for j in components[i*5:i*5+4])-components[i*5+4]['axial_N'])<.1
 export(dest/'抵肩前量级.csv',mids);export(dest/'逐段传矩.csv',profiles);export(dest/'各项拆分.csv',components);export(dest/'摩擦系数对照.csv',limits)
 basis['ghost_3Nm_equivalent_N']=3000/(a+b);basis['ghost_10Nm_equivalent_N']=10000/(a+b)
 save(dest/'等效力臂.json',basis)
 print('Equivalent arms',a,b,'mm. Before metal contact',*[round(x['sum_Nm'],5) for x in mids])
if __name__=='__main__':
 if not __debug__:raise RuntimeError('assertions required')
 p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True)
 main(p.parse_args().dest)
