"""Support function of the Coulomb disk at archived contact geometry.
No grasp edits, no normal-force changes or re-simulation. Unsigned radius in mm.
The second bound fixes the recorded axial tangential reaction at each point.
An upper bound for a historical state does not limit other grasps or predict a new run."""
from pathlib import Path
import hashlib,json,math,csv,argparse
import numpy as np
root=Path(__file__).resolve().parents[1];src=root/'验证/抓持';raw=src/'原始量'
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def out(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='')as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def moving(x,n):
 a=np.r_[0.,np.cumsum(x)]
 return (a[n:]-a[:-n])/n
def bounds(m,folder):
 a=m['action'];hz=m['hz'];f=raw/f'{a}.npz';assert sha(f)==m['package_sha'];save=np.load(f,allow_pickle=False)
 ref=next(r for r in read(src/'旧抓历史.json')['records']if r['action']==a)
 c=save['surface'];motion=save['motion'];keys=save['surface_keys'].tolist()
 k=lambda name:c[:,keys.index(name)]
 idx=k('step').astype(int)-1;digit=k('finger').astype(int);N=len(motion)
 assert np.array_equal(motion[:,0],np.arange(1,N+1))
 assert np.all(k('mu')==.45) and np.all(k('condim')==3)
 assert np.max(k('Ft_N')-k('mu')*k('Fn_N'))<1.e-9
 def sum1(x):return np.bincount(idx,weights=x,minlength=N)
 # Nz_local was logged in the CAD +s direction. The spin axis is its negative.
 z=-k('Nz_local');t=k('Nt');F=k('Tz_N');R=k('radius_mm')/1000;M=k('mu')*k('Fn_N')
 total=k('normal_Nm')+k('friction_Nm')
 assert np.max(abs(k('normal_Nm')-t*R*k('Fn_N')))<1.e-12
 den=np.maximum(0.,1-z*z);tr=np.maximum(0.,1-t*t)
 assert np.max(np.abs(F)-M*np.sqrt(den))<1.e-7
 good=den>1.e-12;inv=np.divide(1.,den,out=np.zeros_like(z),where=good)
 cross=-z*t
 residual=np.maximum(0.,M*M-F*F*inv)
 best=F*cross*inv+np.sqrt(np.maximum(0.,tr-cross*cross*inv)*residual)
 lo=k('normal_Nm')+R*best;hi=k('normal_Nm')+R*M*np.sqrt(tr)
 assert max(total-lo)<1e-8 and max(lo-hi)<1e-8
 actual=sum1(total);upper=sum1(hi);preserve=sum1(lo);ng=sum1(k('Fn_N'));tn=sum1(k('normal_Nm'));tf=sum1(k('friction_Nm'))
 assert max(abs(actual-motion[:,7]-motion[:,8]))<1.e-9
 phi=np.degrees(np.cumsum(motion[:,1:5],axis=0)/hz)
 assert max(abs(phi[-1]-np.array([ref['palm_deg'],ref['core_deg'],ref['ring_axis_deg'],ref['ring_relative_deg']])))<1.e-6
 traction=[]
 for i in [1,2,3]:
    active=i==digit
    load=sum1(k('Fn_N')*active)
    slip=sum1(k('v_phi_mm_s')*k('Fn_N')*active)
    slip=np.divide(slip,load,out=np.zeros_like(slip),where=load>0)
    inertia=k('Fn_N')[active];s=k('station_mm')[active]
    traction.append(dict(action=a,digit=i,net_slip_mm=slip.sum()/hz,smooth_normal_share=float(inertia[s>16.34].sum()/inertia.sum()),axial_position_mm=np.average(s,weights=inertia),mean_normal_N=np.mean(load),transmitted_Nm=total[active].sum()/N,
      peak100_normal_N=max(moving(load,768)),normal_angular_Nm=sum(k('normal_Nm')[active])/N))
 result=[]
 for r in [1,38,77,154,384,768,1536]:
    signals=np.array([moving(x,r)for x in [actual,preserve,upper,tn,tf,ng]])
    i=signals[0].argmax()
    result.append(dict(action=a,window_samples=r,window_ms=r*1000/hz,first_t_at_actual_peak_s=(i+1)/hz,actual_peak_Nm=signals[0,i],
       observed_normal_Nm=signals[3,i],observed_friction_Nm=signals[4,i],normal_load_three_fingers_N=signals[5,i],upper_preserve_at_peak_Nm=signals[1,i],upper_relaxed_at_peak_Nm=signals[2,i],
       max_at_fixed_axial_Nm=max(signals[1]),max_at_fixed_normal_Nm=max(signals[2]),whole_actual_Nm=actual.mean(),whole_fixed_axial_Nm=preserve.mean(),whole_fixed_normal_Nm=upper.mean()))
 assert abs(result[-2]['actual_peak_Nm']-ref['peak100_Nm'])<1.e-9
 blocks=[]
 for j in range(0,N,77):
    q=slice(j,min(N,j+77));u=q.stop-1
    blocks.append(dict(action=a,end_s=(u+1)/hz,palm_deg=phi[u,0],relative_nut_deg=phi[u,3],palm_minus_nut_deg=phi[u,0]-phi[u,2],actual_Nm=np.mean(actual[q]),upper_fixed_axial_Nm=np.mean(preserve[q]),upper_all_friction_Nm=np.mean(upper[q]),total_normal_N=np.mean(ng[q]),smooth_force_ratio=sum1(k('Fn_N')*(k('station_mm')>16.34))[q].sum()/max(ng[q].sum(),1e-12)))
 out(folder/f'{a}_传矩分段.csv',blocks)
 return result,traction
def main(dest):
 dest.mkdir(exist_ok=True,parents=True)
 results=[];tra=[]
 for m in read(raw/'来源.json'):
    a,b=bounds(m,dest);results.extend(a);tra.extend(b);print(a[-2],flush=True)
 out(dest/'传矩窗口.csv',results);out(dest/'分指滑移.csv',tra)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('assertions required')
 p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True)
 main(p.parse_args().dest)
