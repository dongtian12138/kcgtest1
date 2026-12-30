"""Dimension sensitivity only. Keep the original run unchanged.
Translate all three radii of each thread together within the /25 BB/DD
intervals, preserving the stub section, registration and hand geometry.
This is not an identification of a particular manufacturer's tolerances.
"""
from 物理回读 import read,home,sha,Model,sys,Path,np,json,sp,tempfile
import os,csv,shutil,math
import argparse
from 起牙复核 import pose_array
from 牙面检具 import Pair
from j599.helix import pair
from j599.gauge import Clearance
from j599.facets import slice_tooth
def bounds(spec):
    base=[]
    for key,prop in [('BB_in','external_radius'),('DD_in','internal_radius')]:
        ref=np.asarray(spec[prop]);limits=np.array([spec[key][k]for k in ('minor','pitch','major')])*12.7
        minmax=limits-ref[:,None]
        shifts=np.array([minmax[:,0].max(),0.,minmax[:,1].min()])
        assert shifts[0]<0<shifts[2]
        assert (ref[None,:]+shifts[:,None]>=limits[:,0]-1.e-9).all()
        assert (ref[None,:]+shifts[:,None]<=limits[:,1]+1.e-9).all()
        base.append((ref,shifts))
    return base
def shape(f,thread,ex,ix,step=.5):
    (e,a),(i,b)=bounds(thread)
    u=pair(e+a[ex],i+b[ix]);g=Clearance(*u);stack=[]
    with f.open('wb')as stream:
        for j,v in enumerate(u):
            p,t=slice_tooth(v,step)
            if j:
                p[:,[0,2]]*=-1.
                p[:,2]-=.5
            np.array((len(p),len(t)),dtype='<i4').tofile(stream)
            p.astype('<f8').tofile(stream);t.astype('<i4').tofile(stream)
            stack.append((p,t))
    info=dict(external_shift_mm=a[ex],internal_shift_mm=b[ix],external_pitch_d_mm=2*(e[1]+a[ex]),internal_pitch_d_mm=2*(i[1]+b[ix]),
        backlash_mm=g.backlash,external_index=ex,internal_index=ix,step_deg=step,sha256=sha(f))
    return stack,info
def static(folder,out):
    meta=read(folder/'model_provenance.json');z=Model.from_build(meta)
    assert z.variant=='C'and meta['thread']['step_deg']==.5 and z.half==.5
    pose=read(out/'中止姿态.json')['positions'][-1]
    cases=[('recorded',pose_array(pose)),('aligned',pose_array(pose,False,False))]
    import fcl
    with tempfile.TemporaryDirectory()as temp:
        work=Path(temp);pfile=work/'pos';pbin=work/'mesh';exe=work/'check'
        np.asarray([q[1]for q in cases],dtype='<f8').tofile(pfile)
        sp.run(['g++','-std=c++17','-O3','-ffp-contract=off','-I'+str(folder/'finish'),str(Path(__file__).with_name('起牙复核.cpp')),'-o',str(exe)],check=True)
        result=[]
        for a in range(3):
            for b in range(3):
                stack,info=shape(pbin,z.spec['thread'],a,b)
                if a==b==1:assert sha(pbin)==meta['thread']['out_sha']
                raw=sp.check_output([str(exe),str(pbin),str(pfile)],text=True).splitlines()
                gauge=Pair(stack)
                for (kind,q),row in zip(cases,raw):
                    gauge.objects[0].setTransform(fcl.Transform(np.ascontiguousarray(q[:9].reshape(3,3).T),q[9:]))
                    clash=bool(fcl.collide(*gauge.objects,gauge.request,fcl.CollisionResult()))
                    x=np.fromstring(row,sep=' ')
                    assert bool(x[2])==clash
                    # Values beyond the geometric guard are never reported as load-bearing deflections.
                    rec=dict(pose=kind,**info,intersects=clash,triangle_pairs=int(x[2]),beyond_guard=bool(x[0]<-.020),
                        approach_if_valid_um=None if x[0]<-.020 else float(max(0.,-x[0]*1000)))
                    result.append(rec)
                    if kind=='recorded':print(a,b,round(info['backlash_mm'],5),clash,rec['beyond_guard'],rec['approach_if_valid_um'])
        with (out/'公差定姿.csv').open('w',encoding='utf-8-sig')as file:
            w=csv.DictWriter(file,fieldnames=list(result[0]),lineterminator='\n');w.writeheader();w.writerows(result)
def make(src,dst,choice):
    assert choice in ('loose','tight')
    meta=read(src/'model_provenance.json');z=Model.from_build(meta)
    assert z.variant=='C'and meta['thread']['step_deg']==.5 and meta['metal_sliding']['corrector_iterations']==64
    assert not dst.exists() and not dst.is_relative_to(src)
    if shutil.disk_usage(dst.parent).free<305*2**30:raise RuntimeError('disk reserve')
    shutil.copytree(src,dst,ignore=shutil.ignore_patterns('*.so','*.pyc','*.log','__pycache__','MUJOCO_LOG.TXT'))
    f=dst/'finish/socket.bin'
    old=sha(f)
    assert meta['thread']['out_sha']==old==meta['diff']['finish/socket.bin']['output']
    x=0 if choice=='loose'else 2
    surfaces,info=shape(f,z.spec['thread'],x,2-x)
    meta['thread']['out_sha']=info['sha256']
    meta['thread']['indexed']=[dict(vertices=len(s[0]),faces=len(s[1]))for s in surfaces]
    meta['thread']['nominal_reference_sha']=old
    meta['thread']['source_sha']=sha(Path(__file__))
    meta['diff']['finish/socket.bin']['output']=sha(f)
    meta['tolerance']=dict(scope='collision thread dimensions only, mass and viewer unchanged',choice=choice,**info)
    (dst/'model_provenance.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    for f in dst.rglob('*'):
        rel=f.relative_to(dst)
        if f.is_file() and str(rel)not in ('model_provenance.json','finish/socket.bin'):assert sha(f)==sha(src/rel)
    print(meta['tolerance'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path)
    p.add_argument('--out',type=Path,default=home/'验证/压力/起牙')
    p.add_argument('--make',choices=('loose','tight'));p.add_argument('--dest',type=Path)
    a=p.parse_args()
    if a.make:
        if not a.dest:p.error('please specify --dest')
        make(a.source.resolve(),a.dest.resolve(),a.make)
    else:static(a.source.resolve(),a.out.resolve())
