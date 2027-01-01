"""Use the mounted C++ code on a horizontal fixed-body specimen. Only two
coordinates remain mobile. Neither rotation nor free travel is prescribed."""
from pathlib import Path
import numpy as np,math,ctypes as ct,sys,argparse,csv,json,hashlib
from 装载连续 import build,bench,mj,read
root=Path(__file__).resolve().parents[1]
labels='time_s spin_rad spin_speed_rad_s play_mm play_rate_mm_s drive_Nm resistance_Nm phase_rad relief_mm front_N flat_N ramp_N normal_miss_N tangent_open_N cone_excess_N true_open_N linearization_mm delta_stored_J work_J loss_signed_J'.split()
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def table(f,r):
    with f.open('w',encoding='utf-8-sig',newline='')as h:
        w=csv.DictWriter(h,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def raw(m,d,f,q):
    q=np.ascontiguousarray(q,dtype=float);a=np.zeros((len(q),len(labels)),float);msg=ct.create_string_buffer(512)
    n=f(m._address,d._address,len(q),q.ctypes.data,a.ctypes.data,msg)
    if n!=len(a)or msg.value:raise RuntimeError(msg.value,n,len(a))
    assert np.isfinite(a).all()
    return a
def run(m,fn,hz,F,sg,folder):
    step=1./hz;m.opt.timestep=step
    m.opt.gravity[:]=0
    d=mj.MjData(m);d.qpos[:]=[0.,0.]
    # From the centre, seat with a smooth load ramp. Leave the identical
    # 1.55 rad/s drive connected before and after the measured turn.
    t=(np.arange(round(.35*hz))+.5)*step;cmd=np.zeros((len(t),5))
    cmd[:,0]=F*(.5-.5*np.cos(np.minimum(1,t/.15)*math.pi))
    cmd[:,2]=3.5;cmd[:,3]=.03
    warm=raw(m,d,fn,cmd)
    # 20° of run-in, then exactly 360° of actual motion and extra runout.
    v=1.55;t=(np.arange(round(math.radians(415.)/v*hz))+.5)*step
    cmd=np.tile([float(F),0.,3.5,.030,0.],(len(t),1));cmd[:,1]=sg*v*t
    a=raw(m,d,fn,cmd);angle=np.degrees(sg*a[:,1])
    # Choose phase 5° from zero to start the CCW window clear of the first lobe.
    # CW lobe at about 54°, CCW at about 36°: 20° and 380° are clear on both.
    start=int(np.flatnonzero(angle>=20.)[0]);end=int(np.flatnonzero(angle>=380.)[0])
    x=angle[start:end];q=a[start:end];ramp=np.flatnonzero(q[:,11]>1.e-5)
    s=abs(q[:,2])<.05*v
    edges=np.flatnonzero(np.diff(np.r_[0,s,0])).reshape(-1,2)
    bouts=[(round(float(x[j]),4),round((k-j)*1e3/hz,4))for j,k in edges if j>0 and k<len(q) and k-j>=.010*hz]
    clusters=np.split(ramp,np.flatnonzero(np.diff(ramp)>round(.02*hz))+1)if len(ramp)else []
    tops=[float(x[ids[np.argmax(sg*q[ids,6])]])for ids in clusters if len(ids)>1]
    out=dict(force_N=F,dir='CW' if sg>0 else 'CCW',hz=hz,start_deg=float(x[0]),end_deg=float(angle[end]),
      duration_s=(end-start)/hz,events=len(bouts),near_stops_deg_ms=bouts,torque_peaks_deg=tops,peak_spacing_deg=np.diff(tops).tolist(),
      reaction_peak_Nm=float(np.max(sg*q[:,6])),drive_peak_Nm=float(np.max(sg*q[:,5])),min_speed_ratio=float(min(abs(q[:,2]))/v),
      max_speed_rad_s=float(max(abs(q[:,2]))),x_mm=[float(min(q[:,3])),float(max(q[:,3]))],
      normal_law_max_error_N=max(q[:,12]),linear_open_max_N=max(q[:,13]),true_open_max_N=max(q[:,15]),cone_over_N=max(q[:,14]),corner_gap_error_mm=max(q[:,16]),
      signed_balance_J=sum(q[:,19]),max_created_J=max(q[:,19]),positive_increments_J=np.maximum(0.,q[:,19]).sum(),passive_work_J=sum(q[:,18]))
    # The indicated turn always uses measured speed. No exclusion is made
    # for a short deceleration on a flat or a speed change away from a crest.
    sel=np.unique(np.r_[np.arange(0,len(q),max(1,hz//400)),len(q)-1,np.argmax(sg*q[:,6]),np.argmax(sg*q[:,5]),np.argmax(q[:,19])])
    name=('%+g'%F)+'N_'+out['dir']+'_'+str(hz)
    folder.mkdir(exist_ok=True,parents=True)
    np.savetxt(folder/(name+'.csv'),q[sel],fmt='%.12g',header=','.join(labels),delimiter=',',comments='')
    np.savez_compressed(folder/(name+'.npz'),trace=q,channels=labels)
    print(F,sg,hz,'bouts',bouts,'tops',np.round(tops,3),'max',np.round([out['drive_peak_Nm'],out['reaction_peak_Nm']],6),'pressure',out['normal_law_max_error_N'],'E',out['max_created_J'],out['true_open_max_N'],flush=True)
    return out
def main(folder,hzset):
    base=root/'装配/A'
    m=bench(base,True,True)
    assert m.nv==2 and m.nu==0 and mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,'socket')<0
    fn=build(base,True,isolated=True)
    results=[]
    for hz in hzset:
        for F in [0.,5.,-3.,-25.]:
            for sg in [1,-1]:
                results.append(run(m,fn,hz,F,sg,folder))
        p=results[-2:];v=[i['reaction_peak_Nm']for i in p]
        print('difference',abs(v[0]-v[1])/max(v),flush=True)
    mark={'cases':results,'source':{str(x.relative_to(root)):sha(x)for x in [Path(__file__),Path(__file__).with_name('连续求解.cpp'),base/'physics/coupling.hpp',base/'physics/mate_tables.hpp',base/'data/grasp.xml']}}
    (folder/'单插头.json').write_text(json.dumps(mark,ensure_ascii=False,indent=2,allow_nan=False,default=float)+'\n')
    table(folder/'汇总.csv',results)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    p=argparse.ArgumentParser();p.add_argument('--hz',nargs='+',type=int,default=[7680,15360]);p.add_argument('--dest',required=True,type=Path)
    opt=p.parse_args();main(opt.dest,opt.hz)
