"""Test contact normals by virtual work. Includes fitted torque-free and loaded angles.
No use of the controller outcome, ring moment, or speed to choose samples.
"""
from 物理回读 import ct,sdk,sha,home,read,Model,np,tempfile,sp,Path,json,sys
import argparse
def probe(asset,out,inc=2.,step=None):
    recipe=read(asset/'model_provenance.json')
    model=Model.from_build(recipe)
    assert 'metal_law'in recipe
    sys.path.insert(0,str(model.model))
    from importlib import import_module
    dyn=import_module('te38999.dynamics'if model.te else 'j599.dynamics')
    with tempfile.TemporaryDirectory()as scratch:
        path=Path(scratch)/'law.so'
        src=Path(__file__).with_suffix('.cpp')
        sp.run(['g++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared',str(src),*['-I'+str(asset/k)for k in ('physics','control','finish')],
          '-I'+str(sdk/'include'),str(sdk/'libmujoco.so.3.3.7'),'-Wl,-rpath,'+str(sdk),'-o',str(path)],check=True)
        lib=ct.CDLL(str(path))
    # Same interior flank at positive and negative prescribed microapproach.
    # Leading 30 degrees are excluded because the thread start and termination
    # are not conjugate to a complete helicoid. Both loading senses are kept.
    rows=[];labels=[];analytic=[];edge=[]
    step=recipe['thread']['step_deg'] if step is None else step
    for a in np.arange(30.127,350.,inc):
        phi=dyn.start_angle()+np.deg2rad(a)
        seat=dyn.S['shoulder']+dyn.h*np.deg2rad(a-360.)
        for sign in (1.,-1.):
            for mm in (-.004,.002,.008):
                y=seat+(.0 if sign>0 else dyn.G.backlash)-sign*mm
                g=dyn.G.signed(y,phi)
                # At the lead-in, a nominal continuation of the loaded helical
                # plane may lie entirely outside the actual finite material.
                analytic.append(g)
                # Mark an end effect only from the exact finite thread. On
                # a continuous flank advancing along the screw leaves its
                # signed offset unchanged through one mesh cell each way.
                dt=np.radians(step)
                edge.append(any(abs(dyn.G.signed(y+dyn.h*r,phi+r)-g)>1.e-9 for r in (-dt,dt)))
                rows.append([y,phi,sign,dyn.h])
                labels.append([a,mm*1000])
    q=np.array(rows,'<f8');z=np.zeros((len(q),14),'<f8')
    raw=asset/'finish/socket.bin'
    assert sha(raw)==recipe['thread']['out_sha']
    err=ct.create_string_buffer(256)
    with tempfile.TemporaryDirectory()as work:
        if step!=recipe['thread']['step_deg']:
            raw=Path(work)/'test.bin';model.thread(raw,step)
        raw_hash=sha(raw)
        if lib.scan_lead(len(q),ct.c_void_p(q.ctypes.data),str(raw).encode(),ct.c_void_p(z.ctypes.data),err):
            raise RuntimeError(err.value)
    labels=np.array(labels);analytic=np.array(analytic);hit=analytic<0.
    assert np.all(z[:,4]==0)and np.array_equal(z[:,3],z[:,5])
    assert np.array_equal(hit,z[:,0]<0.)and np.array_equal(hit,z[:,3]>0.)
    assert np.all(z[~hit,11]==0.)
    eff=np.zeros((len(q),2))
    eff[hit,0]=-z[hit,7]/z[hit,6]
    eff[hit,1]=-z[hit,10]/z[hit,9]
    thread=model.spec['thread']
    radius=.5*(thread['external_radius'][1]+thread['internal_radius'][1])
    fr=recipe['law']['material']['mu_thread']/np.cos(np.deg2rad(.5*thread['included_angle_deg']))
    theory=(dyn.h+radius*fr)/(1.-dyn.h*fr/radius)
    assert np.isfinite(eff).all()
    def metric(v):
        return [float(x)for x in np.quantile(v,[0,.5,.95,1])]
    edge=np.array(edge)
    regular=hit&~edge
    info=dict(model=model.variant,mesh_sha=raw_hash,step_deg=step,samples=len(q),free_starts=int(np.sum((labels[:,1]>0)&~hit)),active_samples=int(sum(hit)),
        lead_per_rad_mm=dyn.h,with_friction_mm=theory,statistics=['min','median','p95','max'],
        dry_error_mm=metric(abs(eff[hit,0]-dyn.h)),sliding_error_mm=metric(abs(eff[hit,1]-theory)),
        interior_count=int(regular.sum()),dry_interior_error_mm=metric(abs(eff[regular,0]-dyn.h)),
        sliding_interior_error_mm=metric(abs(eff[regular,1]-theory)),end_count=int(sum(hit&edge)),
        end_angles_deg=sorted(set(labels[hit&edge,0].tolist())),
        traction_direction_errors=int((q[hit,2]*z[hit,6]>=0).sum()),opposing_load_fraction=metric(z[hit,12]/z[hit,11]),
        lateral_over_axial=metric(z[hit,8]/abs(z[hit,6])),fallback_count=int(sum(z[:,2])),slip_fraction=metric(z[hit,13]),
        contact_range_2um_N=metric(abs(z[(labels[:,1]==2)&hit,6])),contact_range_8um_N=metric(abs(z[(labels[:,1]==8)&hit,6])))
    label=model.variant+'_'+str(step).replace('.','p')
    out.mkdir(exist_ok=True,parents=True)
    np.savetxt(out/(label+'.csv'),np.c_[labels,analytic,edge,q,z,eff],fmt='%.10g',delimiter=',',comments='',
        header='angle_deg,microapproach_um,analytic_signed_mm,finite_end,depth_mm,phi_rad,sign,lead_per_rad_mm,gap_mm,ncontact,n_bisector,cross,orphan,covered,Fz_N,Mz_Nmm,Fxy_N,Fz_mu_N,Mz_mu_Nmm,normal_N,opposite_N,tangent_error,dry_mm,sliding_mm')
    (out/(label+'.json')).write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print(info)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--inc',type=float,default=2.)
    p.add_argument('--step',nargs='+',type=float,choices=[.25,.5,1.],default=[None])
    a=p.parse_args()
    for step in a.step:probe(a.model.resolve(),a.out,a.inc,step)
