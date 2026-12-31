"""Evaluate both versions of the exact triangle test on S5 bench poses.
Two completely separate Scene objects also exercise the inlet mesh.
Geometry only, no contact integration and no confirmation of assembly."""
from 五版 import *
import numpy as np
def check():
    src=published('P51');folder=D/'五版几何';folder.mkdir(exist_ok=True)
    overlay=baseline()
    for k,z in overlay.items():
        if k.startswith('finish/')and k.endswith(('.hpp','.inc','.cu')):(folder/Path(k).name).write_text(z)
    file=S5/'验证/三维/C_7680.npz'
    with np.load(file)as data:
        values=data['trace'];keys=list(data['channels'])
    from scipy.spatial.transform import Rotation
    ids=np.unique(np.r_[np.linspace(0,len(values)-1,68).astype(int),np.arange(33350,35620,56)])
    cut=values[ids]
    def pick(k):return cut[:,keys.index(k)]
    r=Rotation.from_quat(np.column_stack([pick('core_q'+a)for a in 'xyzw'])).as_matrix()
    ring=r@np.diag([-1.,1.,-1.])@Rotation.from_euler('z',pick('spin_rad')).as_matrix()
    body=np.column_stack((pick('core_x_mm'),pick('core_y_mm'),-pick('core_mm')))
    p=body+ring[:,:,2]*(.525-pick('x_mm'))[:,None]
    # Geometry-only perturbations to include sector boundaries and cases
    # beyond operating clearance. Never treated as physically feasible poses.
    pts=np.column_stack((ring.reshape(-1,9),-np.einsum('nji,nj->ni',ring,p)))
    rr=Rotation.from_euler('z',np.arange(0,360,15),degrees=True).as_matrix()@np.diag([-1.,1.,-1.])
    stress=np.column_stack((rr.reshape(-1,9),np.zeros((len(rr),3))))
    stress[:,9]=np.linspace(-.98,.98,len(rr));stress[:,11]=-np.linspace(4.5,14.,len(rr))
    x=np.vstack((pts,stress));x.astype('<f8').tofile(folder/'pose')
    raw=(src/'finish/plant.hpp').read_text()
    rim=raw[raw.index('        inlet.A=mesh.A;'):raw.index('inlet_ready=true;')]
    rim=once(rim,'article::half','.525')
    text='''#include <sstream>
#include <iostream>
#include <iomanip>
#include <surface.hpp>
using namespace threaded;
int main(int argc,char**argv){
 static_assert(nqring==48);
 Scene mesh,inlet;
 mesh.init(argv[1]);
'''+rim+'''
 std::cout<<std::hexfloat;
 Xform pose;
 while(std::cin.read((char*)&pose,sizeof(pose))){
  for(auto s:{&mesh,&inlet}){
   s->scan(pose);
   auto& x=s->cross;
   std::cout<<s->contacts.size()<<" "<<s->min_d<<" "<<x.active<<" "<<x.covered<<" "<<x.projected<<" "<<x.grazing<<" "<<x.filled<<" "<<x.orphan<<" "<<x.depth;
   for(auto& a:s->contacts)std::cout<<" "<<a.d<<" "<<a.n.x<<" "<<a.n.y<<" "<<a.n.z<<" "<<a.p.x<<" "<<a.p.y<<" "<<a.p.z<<" "<<a.h.kind<<" "<<a.h.a<<" "<<a.h.b;
   std::cout<<"\\n";
  }
 }
}
'''
    here=folder/'clip.cpp';here.write_text(text)
    from 几何 import flags
    cc=['nvcc','-arch=sm_86','-std=c++17','--expt-relaxed-constexpr','--fmad=false','--ftz=false','--prec-div=true','--prec-sqrt=true','-O3','-Xcompiler','-fPIC,-ffp-contract=off','-c','overlap.cu','-o','overlap.o']
    sp.run(cc,cwd=folder,check=True)
    for mode,path,extra in [('cpu',src/'finish',[]),('gpu',folder,flags(folder))]:
        sp.run(['g++','-march=native','-std=c++17','-ffp-contract=off','-O3','-I'+str(path),here,*extra,'-o',folder/mode],check=True,cwd=folder)
        with (folder/'pose').open('rb')as inp,(folder/(mode+'.txt')).open('w')as dst:
            sp.run([folder/mode,src/'finish/socket.bin'],stdin=inp,stdout=dst,check=True)
        print(mode,sha(folder/(mode+'.txt')),flush=True)
    cpu=(folder/'cpu.txt').read_text().splitlines();gpu=(folder/'gpu.txt').read_text().splitlines()
    assert len(cpu)==len(gpu)==2*len(x)
    diff=[i for i,(a,b)in enumerate(zip(cpu,gpu))if a!=b]
    doc=dict(published=sha(S5/'文件清单.sha256'),asset=sha(src/'finish/socket.bin'),source=sha(file),poses=sha(folder/'pose'),sampler=sha(Path(__file__)),
        count=len(ids),perturbed=len(stress),contact_slots=144,observed=[sum(int(a.split()[2])for a in cpu[k::2])for k in (0,1)],
        native=sha(folder/'cpu.txt'),accelerated=sha(folder/'gpu.txt'),diff=diff,header={k:sha(folder/k)for k in ('parallel.hpp','overlap.cu','surface.hpp','crossing.hpp','functions.inc')})
    print(len(x),doc['observed'],len(diff),'mismatch')
    if diff:
        for i in diff[:3]:
            for j,(a,b)in enumerate(zip(cpu[i].split(),gpu[i].split())):
                if a!=b:print(i,j,a,b);break
    assert min(doc['observed'])>0 and not diff
    write(O/'五版几何对照.json',doc)
if __name__=='__main__':assert __debug__;check()
