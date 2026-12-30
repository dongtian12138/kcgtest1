"""Reconstruct signed flank loads from a frozen action, saving no new verdict.
The unchanged original step must reproduce both sidecars before any results are used.
"""
import csv,json,subprocess as sp,os,sys,numpy as np,math,tempfile,argparse
from pathlib import Path
from 峰段复核 import compile_probe,read,digest
base=Path(__file__).resolve().parents[1]
def analyze(build,folder,out,tmp):
    m=folder.with_name(folder.name+'-meter');f=folder/'finish'
    config=read(f/'request.json');sub=config['sub'];hz=1920*sub
    u=read(m/'summary.json')
    assert digest(m/'2.f64')==u['stages']['finish']['file_sha256']and u['stages']['finish']['Hz']==hz
    z=np.memmap(m/'2.f64',mode='r',dtype='<f8').reshape(-1,22)
    a=np.memmap(m/'m2_steps.f64',mode='r',dtype='<f8').reshape(-1,18)
    assert len(a)==len(z)
    i=int(a[:,9].argmax());now=float(z[i,0])
    acts=np.genfromtxt(f/'phases.csv',delimiter=',',names=True)
    jj=np.where((acts['t0']<now)&(acts['t0']+acts['duration']>now-1.e-9))[0]
    assert len(jj)==1
    j=int(jj[0]);start=acts['t0'][j];stop=start+acts['duration'][j]
    assert (f/f'trajectory.csv.at_{j}').is_file(),j
    print(folder.name,'t',now,'freq',hz,'phase',j,'N',float(a[i,9]),flush=True)
    sel=(z[:,0]>start+.3/hz)&(z[:,0]<=stop+.3/hz)
    assert abs(sel.sum()/hz-acts['duration'][j])<1.e-7
    with tempfile.TemporaryDirectory(dir=tmp)as work:
        work=Path(work)
        s=(build/'finish/plant.hpp').read_text()
        end='        loaded=__builtin_popcountll(ids[0])+__builtin_popcountll(ids[1]);'
        assert s.count(end)==1
        block=r"""
        const char*at=std::getenv("J35_SEPARATE_FORCES");
        if(!at || std::abs(d->time-std::strtod(at,nullptr))>12.2*sys.dt)return;
        static std::ofstream stream(std::string(std::getenv("J35_LOG"))+"/internal.bin",std::ios::binary);
        // The relative pose and the active contacts are all PRE-integration.
        // Time stamps have the same end-of-step convention as the force ledger.
        V3 A{},N{},Z{};int id=inside.end;
        for(const auto &h:mesh.contacts){
            if(!(h.d<mesh.skin))continue;
            if(kind[id]!=int(THREAD))throw std::runtime_error("thread order");
            const auto&c=d->contact[id];
            double wrench[6]{};mj_contactForce(m,d,id,wrench);
            if(m->geom_bodyid[c.geom[1]]!=sys.ring)throw std::runtime_error("sign");
            const V3 p0=socket_inv.apply(v3(c.pos)),n=map3(socket_inv.r,v3(c.frame));
            R3 R{};std::copy_n(c.frame,9,R.data());
            const V3 F=scale(.001,map3(socket_inv.r,map3(transpose(R),v3(wrench))));
            const V3 NR=scale(.001*wrench[0],n);
            A=plus(A,F);N=plus(N,NR);
            const double out[]={d->time,double(id),double(h.h.kind),double(h.h.a),double(h.h.b),
                p0[0],p0[1],p0[2],n[0],n[1],n[2],c.dist,wrench[0]*.001,F[0],F[1],F[2],
                row[THREAD].normal,row[THREAD].force[0],row[THREAD].force[1],row[THREAD].force[2],
                row[THREAD].moment[2],row[THRUST].normal,row[SEAL].normal,row[STOP].normal};
            stream.write(reinterpret_cast<const char*>(out),sizeof(out));id++;
        }
        for(int j=0;j<3;j++)if(std::abs(A[j]-row[THREAD].force[j])>1.e-8)
            throw std::runtime_error("thread sum");
        stream.flush();
"""
        (work/'plant.hpp').write_text(s.replace(end,end+block))
        lib=compile_probe(build,work,hz)
        env=dict(os.environ,J35_SEPARATE_FORCES=repr(now),J35_WINDOW_THREAD='1')
        sp.run([sys.executable,'-Bu',str(Path(__file__).with_name('峰段复核.py')),'--internal',
              str(build),str(folder),str(work),str(j),str(sub),str(lib)],cwd=build,env=env,check=True)
        b=np.fromfile(work/'internal.bin',dtype='<f8').reshape(-1,24)
        assert np.array_equal(a[sel],np.fromfile(work/'thread.f64',dtype='<f8').reshape(-1,18))
        assert np.array_equal(z[sel],np.fromfile(work/'2.f64',dtype='<f8').reshape(-1,22))
        run=read(work/'run.json')
    out.mkdir(exist_ok=True,parents=True)
    name=folder.name
    np.savetxt(out/(name+'.csv'),b,delimiter=',',fmt='%.13g',comments='',
       header='t_s,contact,feature_type,a,b,x_mm,y_mm,z_mm,nx,ny,nz,gap_mm,N_N,Fx_N,Fy_N,Fz_N,total_normal_N,sum_x_N,sum_y_N,sum_z_N,moment_z_Nmm,thrust_N,seal_N,stop_N')
    c=b[abs(b[:,0]-now)<1.e-7]
    assert len(c)==a[i,4] and abs(c[:,12].sum()-a[i,9])<1.e-6
    assert np.max(abs(c[:,13:16].sum(0)-c[0,17:20]))<1.e-6
    stats=dict(key=name,hz=hz,peak_time_s=now,phase=j,verified_steps=int(sel.sum()),warnings=run['warnings'],
        reproduced_all_18_and_22_fields=True,active=int(len(c)),loaded=int(sum(c[:,12]>1.e-8)),
        normal_N=float(c[:,12].sum()),normal_vector_N=(c[:,12]@c[:,8:11]).tolist(),spatial_force_N=c[0,17:20].tolist(),
        resultant_N=float(np.linalg.norm(c[0,17:20])),moment_Nm=float(c[0,20]*.001),
        thrust_face_N=float(c[0,21]),seal_N=float(c[0,22]),seat_N=float(c[0,23]),
        finger_normal_N=z[i,[4,10,16]].tolist(),feature_groups={},
        checkpoint=digest(f/f'trajectory.csv.at_{j}'),measure_sha=digest(m/'2.f64'),thread_sha=digest(m/'m2_steps.f64'))
    for label,idx in [('positive',c[:,10]>.4),('negative',c[:,10]<-.4),('radial',abs(c[:,10])<=.4),('supplement',c[:,2]==3),('primary',c[:,2]!=3)]:
        x=c[idx]
        stats['feature_groups'][label]=dict(count=len(x),N=float(x[:,12].sum()),normal_Z_N=float(x[:,12]@x[:,10]),Fz_N=float(x[:,15].sum()))
    (out/(name+'.json')).write_text(json.dumps(stats,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print('vectors',stats['normal_vector_N'],stats['spatial_force_N'],stats['resultant_N'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('build',type=Path);p.add_argument('trial',type=Path)
    p.add_argument('--out',type=Path,default=base/'验证/静摩擦/牙面分力');p.add_argument('--tmp',type=Path)
    u=p.parse_args();analyze(u.build.resolve(),u.trial.resolve(),u.out.resolve(),u.tmp.resolve()if u.tmp else None)
