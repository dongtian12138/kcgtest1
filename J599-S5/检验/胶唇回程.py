"""Independent check on all 128 local depths, on already solved paths.
Evaluates both the full-seat switch and an experimental partial-unloading law.
No force is fed back to the saved motion. Times refer to the end of the force step.
"""
from pathlib import Path
import csv,numpy as np,ctypes as ct,json,hashlib,subprocess,tempfile,argparse
base=Path(__file__).resolve().parents[1]
V=base/'验证';F=base/'材料/局部回线'
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def build(tmp):
 p=Path(tmp)/'lips.cpp'
 p.write_text(r'''#include <cmath>
#include "力表/lip10_empty.hpp"
#include "力表/lip10_socket.hpp"
extern "C" void response(int n,int b,const double*depth,const double*unload,double*state,double*out){
    const auto&t=b?lip10::socket::model:lip10::empty::model;
    for(int i=0;i<n;i++){
        double* y=out+6*i;
        std::fill(y,y+6,0.);
        for(int j=0;j<128;++j) {
            const double d=depth[i*128+j],prev=state[j];
            auto q=t.trial(d,prev);auto u=t.at(t.load,d);
            auto a=prev>=t.end||d>=t.end?t.at(unload,d):u;
            y[0]+=a.force;y[1]+=q.force;y[2]+=u.force;
            y[3]+=q.peak>=t.end;y[4]+=d<prev&&d>t.start&&prev<t.end;
            y[5]=std::max(y[5],std::abs(a.force-q.force));
            state[j]=q.peak;
        }
    }
}''')
 so=Path(tmp)/'lip.so'
 subprocess.run(['g++','-O2','-std=c++17','-shared','-fPIC','-ffp-contract=off','-I'+str(F),p,'-o',so],check=True)
 fn=ct.CDLL(str(so)).response;fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*4;fn.restype=None
 return fn
def write(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='')as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def evaluate(k,f,fn,dest):
 s=read(base/'模型/spec.json');term=s['contact']['lip_a'];G=s['mechanics']['G_lip']
 axes=np.loadtxt(base/'模型/contacts.csv',delimiter=',',skiprows=1,usecols=(3,4))
 name='empty'if k=='A'else'socket'
 qs=np.loadtxt(base/'模型/力学'/('lip_'+name+'.csv'),skiprows=1,delimiter=',')
 assert axes.shape==(128,2)and len(qs)==401
 unload=qs[:,3].copy()
 with np.load(f,allow_pickle=False)as z:
    names=z['channels'].tolist();a=z['trace']
 if f.parent.name=='长保持':
    with np.load(f.parents[1]/'三维'/f'{k}_7680.npz',allow_pickle=False)as z:pre=z['trace'][:30720]
    assert abs(pre[-1,0]-4.)<1.e-8 and abs(a[0,0]-4.-1/7680)<1.e-8
    a=np.vstack((pre,a))
 assert names[79:83]==['core_qw','core_qx','core_qy','core_qz']
 # State that generated the force on row j is the end pose of row j-1.
 m=a[:-1];b=a[1:];idx=np.flatnonzero(m[:,1]>14.18);keep=slice(idx[0],idx[-1]+1);m=m[keep];b=b[keep]
 assert len(m)>0
 # Each test starts in the open state; include every intermediate sample.
 assert m[0,1]<qs[0,0] and np.max(np.diff(m[:,0]))<.0002
 w,x,y,z=m[:,79:83].T
 zx=2*(x*z-w*y);zy=2*(y*z+w*x);one_zz=2*(x*x+y*y)
 depth=np.ascontiguousarray(m[:,1,None]+term*one_zz[:,None]-zx[:,None]*axes[None,:,0]-zy[:,None]*axes[None,:,1])
 def solve(d,u): 
    out=np.zeros((len(d),6));fn(len(d),int(k=='B'),d.ctypes.data,unload.ctypes.data,u.ctypes.data,out.ctypes.data);return out
 prev=np.zeros(128)
 y1=solve(depth,prev)
 u=np.zeros(128);j=len(depth)//2
 y2=np.vstack((solve(depth[:j],u),solve(depth[j:],u)))
 assert np.array_equal(y1,y2) and np.array_equal(u,prev)
 assert np.isfinite(y1).all()and np.max(abs(y1[:,3]-b[:,60]))<1.e-6
 d=y1[:,1]*G-y1[:,0]*G
 threshold=int(np.argmax(abs(d)))
 label=f.stem
 obj=dict(case=k,test=label,source=sha(f),n=len(m),split_restore_identical=True,history_mismatch=int(np.sum(y1[:,3]!=b[:,60])),
   max_depth_mm=np.max(depth),mean_depth_at_max_difference_mm=m[threshold,1],max_active_partial_lips=int(max(y1[:,4])),steps_with_partial_cycle=int(np.count_nonzero(y1[:,4])),
   partial_minus_switch_peak_N=max(abs(d)),partial_minus_switch_rms_N=np.sqrt(np.mean(d*d)),switch_vs_resolved_force_peak_N=max(abs(G*y1[:,0]-b[:,95])),
   min_total_force_switch_N=min(y1[:,0])*G,min_total_force_partial_N=min(y1[:,1])*G,
   max_individual_difference_N=max(y1[:,5])*G)
 print(k,label,round(obj['partial_minus_switch_peak_N'],5),'N',round(obj['switch_vs_resolved_force_peak_N'],6),'N',flush=True)
 ix=np.unique(np.r_[np.arange(0,len(d),8),len(d)-1,threshold,np.argmin(y1[:,0]),np.argmin(y1[:,1])])
 write(dest/(label+'_128孔.csv'),[dict(t_s=b[i,0],center_D_mm=m[i,1],min_depth_mm=min(depth[i]),max_depth_mm=max(depth[i]),seated_lips=int(y1[i,3]),partial_lips=int(y1[i,4]),
     primary_N=y1[i,0]*G,experimental_N=y1[i,1]*G,loading_only_N=y1[i,2]*G,resolved_N=b[i,95])for i in ix])
 return obj
def main(dest):
 dest.mkdir(exist_ok=True,parents=True)
 with tempfile.TemporaryDirectory()as d:
    fn=build(d);rows=[]
    for k in 'AB':
        for folder,suffix in [('三维','7680'),('长保持','150')]:
            f=V/folder/f'{k}_{suffix}.npz'
            rows.append(evaluate(k,f,fn,dest))
 write(dest/'加载史对照.csv',rows)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('assertions required')
 p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True)
 main(p.parse_args().dest)
