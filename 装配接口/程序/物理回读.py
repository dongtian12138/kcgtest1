"""Compile exactly the same three-dimensional contact code as an isolated B4 clone."""
import tempfile,subprocess as sp,numpy as np,json,sys,ctypes as ct,os
from pathlib import Path
import mujoco as mj
from importlib import import_module
home=Path(__file__).resolve().parents[1];sys.path.insert(0,str(home))
from 接口几何 import Model,read,sha
sdk=Path(mj.__file__).resolve().parent
def compile_query(asset):
    with tempfile.TemporaryDirectory()as d:
        so=Path(d)/'read.so'
        sp.run(['g++','-O3','-std=c++17','-ffp-contract=off','-fPIC','-shared',str(Path(__file__).with_suffix('.cpp')),*['-I'+str(asset/k)for k in ('physics','control','finish')],'-I'+str(sdk/'include'),
             str(sdk/'libmujoco.so.3.3.7'),'-Wl,-rpath,'+str(sdk),'-o',str(so)],check=True)
        lib=ct.CDLL(str(so))
    err=ct.create_string_buffer(256)
    def query(rows):
        p=np.ascontiguousarray(rows,dtype='<f8')
        assert p.ndim==2 and p.shape[1]==6
        out=np.zeros((len(p),27))
        if lib.physical(len(p),ct.c_void_p(p.ctypes.data),ct.c_void_p(out.ctypes.data),err):raise ValueError(err.value.decode())
        assert np.array_equal(out[:,20],out[:,21]) and np.isfinite(out).all()
        return out
    return lib,err,query
def test(asset,thread_check=True,out=None):
    if out is None:
        info=read(asset/'model_provenance.json')
        out=home/'验证'/('压力/检具' if 'metal_sliding'in info else '跨界/检具' if 'incident_support'in info else '三次/检具' if 'observed_turn'in info else '逐牙' if 'thread_witness'in info else '')
    out.mkdir(parents=True,exist_ok=True)
    meta=read(asset/'model_provenance.json');tag=meta['target'];model=Model.from_build(meta)
    sys.path.insert(0,str(model.model))
    dyn=import_module(('te38999' if model.te else 'j599')+'.dynamics')
    lib,err,query=compile_query(asset)
    D=np.r_[np.arange(6.,15.,.002),15.,15.0114,np.arange(15.,6.,-.002)]
    p=np.zeros((len(D),6));p[:,0]=D
    r=query(p)
    def lookup(name,c):
        v=np.loadtxt(model.model/'力学'/(name+'.csv'),delimiter=',',skiprows=1)
        return np.interp(D,v[:,0],v[:,c],left=0.)
    lip='lip_'+model.tag
    prm=meta["law"].get("material",{})
    seal=128*prm.get("G_lip",1.)*np.where(np.arange(len(D))<=np.argmax(D),lookup(lip,1),lookup(lip,3))+prm.get('G_ring',1.)*lookup('seal_ring',1)
    pin=lookup('pin',1)*model.npairs
    stroke=lookup('pin',2)*model.npairs
    shield=lookup('shield',2)
    def qa(a,b):
        d=abs(a-b);j=d.argmax()
        return dict(abs_max_N=float(d[j]),q99_N=float(np.percentile(d,99)),at_mm=float(D[j]),at_stop_N=float(a[np.argmax(D)]),reference_stop_N=float(b[np.argmax(D)]))
    stats=dict(target=tag,material=prm,rows=len(p),sha256_table=meta['law']['sha256'],max_wet=int(r[:,20].max()),max_bore_N=float(max(r[:,8])),
        pin_radial=qa(r[:,14],pin),pin_elastic=qa(r[:,12],stroke),seal_force=qa(r[:,17],seal),shield_radial=qa(r[:,4],shield),
        shield_axial=qa(r[:,2],lookup('shield',3)),max_group_loss_N=float(max(r[:,22])),max_group_couple_error_Nmm=float(max(r[:,23])),
        extrapolation_counts=r[-1,24:].astype(int).tolist())
    print('centred',stats,flush=True)
    assert stats['max_wet']==model.npairs and max(r[:,8])==0.
    off=[]
    for dx in (0.,.01,.04,.06,.08,.115,.3,.71):
        for depth in (10.24,10.65,11.6,11.89,12.05,12.5,14.5):
            off.append([depth,0,0,0,dx,0.])
    dev=np.array(off)
    v=np.array([query([s])[0]for s in off])
    np.savetxt(out/(tag+'_侧偏.csv'),np.c_[dev[:,[0,4]],v],delimiter=',',comments='',header='D_mm,offset_mm,'+','.join(k+'_'+f for k in ('band','bore','clip','seal') for f in ('x_N','y_N','z_N','pressure_N','radial_N'))+',wet,groups,loss_N,loss_Nmm,leaf_oob,band_oob,wrong')
    if thread_check:
        g=dyn.G
        q=[]
        for phi in np.deg2rad(np.arange(0.,120.,2.)):
            for play in (-.5,0.,.5):
                for delta in (-.012,.012):
                    q.append([g.first(phi)+model.half-play+delta,phi,play])
        for phi in np.linspace(dyn.start_angle(),dyn.start_angle()+np.pi*2,95):
            s=model.S['shoulder']+(phi-dyn.start_angle()-np.pi*2)*dyn.h
            # Take both sides of a real contact boundary of the open channel.
            for a,b in g.intervals(phi):
                if min(abs(s-b),abs(s-a))<1.e-6:
                    for delta in (-.012,.012):
                        q.append([s+(delta if abs(s-a)<1.e-6 else -delta),phi,model.half])
        a=np.array(q,dtype='<f8');rows=np.zeros((len(q),6),dtype='<f8')
        exe=asset/'finish/socket.bin'
        assert sha(exe)==meta['thread']['out_sha']
        if lib.thread(len(q),ct.c_void_p(a.ctypes.data),str(exe).encode(),ct.c_void_p(rows.ctypes.data),err):raise ValueError(err.value.decode())
        np.savetxt(out/(tag+'_三维碰牙.csv'),np.c_[a,rows],delimiter=',',header='body_depth_mm,phi_rad,play_mm,min_gap_mm,count,cross,covered,orphan,projected',comments='')
        bad=(rows[1::2,0]>=0.)|(rows[0::2,0]<=0.)
        s=dict(samples=len(q),pairs=len(bad),mismatched=int(bad.sum()),first_wrong=a[1::2][bad][:3].tolist(),
            crossed=int((rows[:,2]>0).sum()),orphan=int(rows[:,4].sum()),uncovered=int(np.sum(rows[:,2]!=rows[:,3])))
        stats['mesh']=s
        print('mesh',s,flush=True)
        assert not any(s[t]for t in ['mismatched','orphan','uncovered'])
    if prm.get('G_lip',1.)!=1.:tag+='_'+str(prm['G_lip'])
    (out/(tag+'_空间检具.json')).write_text(json.dumps(stats,indent=2))
    assert stats['seal_force']['abs_max_N']<.05 and stats['pin_radial']['abs_max_N']<.2 and stats['pin_elastic']['abs_max_N']<.2
    return stats
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('asset',type=Path)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--skip-thread',action='store_true')
    args=ap.parse_args()
    test(args.asset.resolve(),not args.skip_thread,args.out)
