"""After the C centre crosses the lip, test the reference frame of the
external pull only. This is an alternate input boundary, not a change
to geometry, friction, material, mass or the benchmark score."""
from pathlib import Path
import argparse,tempfile,os,sys,shutil,importlib.util,hashlib,json,csv
import numpy as np
from 连续台架 import register,plan,root,sha,mj,motion,names
from 装载连续 import bench
V=root/'验证/退出'
def compiled(work):
 p=Path(__file__).with_name('连续求解.cpp');z=p.read_text()
 s=z.index('            const double vbody=axial?')
 e=z.index('            // external[2]',s)
 fragment='''            if(axial)throw std::runtime_error("expected 8 coordinates");
            // Same application point as the original: slide/hinge origin.
            // P=core - qplay * axis, with axis=R ez, omega in core coordinates.
            // Pull along fixed socket -Z. Q=-f*grad(Pz). Power is -f*Pdot_z.
            double R[9];mju_quat2Mat(R,d->qpos+3);
            const double q=d->qpos[nq-2];
            const double closing=d->qvel[nv-2]*R[8]+q*(R[6]*d->qvel[4]-R[7]*d->qvel[3])-d->qvel[2];
            const double f=F-dash*closing;
            d->qfrc_applied[0]=d->qfrc_applied[1]=0.;
            d->qfrc_applied[2]=-1000.*(external[0]+f);
            d->qfrc_applied[3]=-1000.*q*R[7]*f;
            d->qfrc_applied[4]= 1000.*q*R[6]*f;
            d->qfrc_applied[nv-2]=1000.*R[8]*f;
            const double powF=(d->qfrc_applied[2]+1000.*external[0])*d->qvel[2]
                +d->qfrc_applied[3]*d->qvel[3]+d->qfrc_applied[4]*d->qvel[4]+d->qfrc_applied[nv-2]*d->qvel[nv-2];
            if(std::abs(powF-1000.*f*closing)>1.e-6)throw std::runtime_error("pull direction power");
'''
 (work/p.name).write_text(z[:s]+fragment+z[e:])
 q=p.with_name('装载连续.py');shutil.copyfile(q,work/q.name)
 sp=importlib.util.spec_from_file_location('fixed_pull',work/q.name);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
 return m.build(root/'装配/C',False,True)
def one(dest):
 dest.mkdir(exist_ok=True,parents=True)
 for e in ['BENCH_MAX_CLOSING_NM','J35_BEARING_LOG','B4_M2_TRACE']:os.environ.pop(e,None)
 hz=7680;path=V/'起点/C_7680_末.npz'
 z=np.load(path,allow_pickle=False);reg=V/'C_7680_原驱动.npz'
 inp=np.load(reg,allow_pickle=False)
 mdl=root/'装配/C';m=bench(mdl,False);m.opt.timestep=1/hz
 d=mj.MjData(m);mj.mj_setState(m,d,z['state'],mj.mjtState.mjSTATE_INTEGRATION)
 assert z['model_sha'].item()==sha(mdl/'model_provenance.json')
 assert abs(d.time-z['t'])<1e-8
 cmd=inp['drive'];assert max(abs(cmd[:,0]))==0. and max(abs(cmd[:,1]))==3.
 os.environ['BENCH_KEEP_FREE']='1'
 with tempfile.TemporaryDirectory()as tmp:
    f=Path(tmp)/'nose.f64';f.write_bytes(b'')
    os.environ['J599_INLET_TRACE']=str(f)
    a=motion(mdl/'finish/socket.bin',m,d,compiled(Path(tmp)),cmd,hz//8,sys.stdout,history=z['history'].copy())
    s=np.fromfile(f,dtype='<f8').reshape(-1,6)
 assert len(a)==len(cmd) and np.max(a[:,29])<1e-5 and np.isfinite(a).all()
 rows=[]
 for name,q,aux in [('随动轴',inp['trace'],inp['inlet']),('固定轴',a,s)]:
    r=np.maximum(-q[:,1]-24*np.sin(q[:,18])+31.*np.minimum(0.,np.cos(q[:,18])),np.hypot(q[:,77],q[:,78])-np.hypot(24,31)-np.hypot(23,23))
    clear=(r>0)&(q[:,6]==0.)&(q[:,19]==0.)&(q[:,8]==0.)
    i=np.flatnonzero(clear)
    rows.append(dict(input_frame=name,source_sha=sha(path),time_s=q[-1,0]-z['t'],D_end_mm=q[-1,1],peak_lateral_mm=max(q[:,17]),tilt_max_deg=np.degrees(max(q[:,18])),
         peak_guide_plus_mouth_N=max(q[:,19]),max_mouth_N=max(aux[:,3],default=0.),first_clear_ms=(i[0]+1)*1000/hz if len(i)else None,
         clear_at_end=bool(clear[-1]),end_guide_plus_mouth_N=q[-1,19],command=hashlib.sha256(cmd.tobytes()).hexdigest()))
 np.savez_compressed(dest/'C_固定轴.npz',trace=a,drive=cmd,channels=names,inlet=s)
 with (dest/'同载荷换参考轴.csv').open('w',encoding='utf-8-sig',newline='')as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print(rows,flush=True)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('assertions required')
 p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True);one(p.parse_args().dest)
