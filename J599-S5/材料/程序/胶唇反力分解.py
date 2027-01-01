"""Resolve signed axial traction from loaded obstacle segments in the L10 cell.
The two force components are sums over unilateral pressures with opposite
normal directions. D changes the obstacle gauge, not the friction law.
"""
from 材料参数 import *
from 轴对称 import Solid,closest
import csv
def decompose(tag):
    src=np.load(root/('输入/唇口_'+tag+'.npz'),allow_pickle=False)
    j=int(src['index']);x=src['x'];curve=src['curve']
    i=int(np.argmin(curve[:,1])) if tag!='populated'else j
    z=Solid('lip',10,kp=12000.,beta=.25,vol_log=True,socket_metal=tag!='empty')
    if tag=='populated':z.pin_radius=B['pin_d']/2.
    assert x.shape==z.x.shape and 0<=i-j<5
    for h in range(j,i+1):
        D=float(curve[h,0])
        x,stats=z.solve(x,D,maxiter=60)
        assert abs(stats['force_N']-curve[h,1])<1.e-5
    # Rebuild contact from the deformed coordinates. No tabulated axial sign
    # or branch force feeds the pressure reconstruction.
    y=z.T@x
    dep,n,corner=closest(y,z.cut,z.inside,D)
    normal=dep*z.kp*z.cw
    fz=normal*n[:,1]
    assert np.all(normal>=0.)
    n0=B['count']
    # Assigned by nearest segment (a shared endpoint may go to either segment).
    p=z.cut+[0.,D]
    a=p[:-1];q=p[1:]-a
    k=np.clip(np.sum((y[:,None,:]-a)*q,axis=2)/np.sum(q*q,axis=1),0.,1.)
    leg=np.argmin(np.linalg.norm(a+k[:,:,None]*q-y[:,None,:],axis=2),axis=1)
    names=(['hood_throat','hood_mouth']if tag!='empty'else['rear_bore'])+['back_ledge','front_bore','guide_cone','front_land','face']
    assert len(names)==len(a)
    pocket={}
    for h,name in enumerate(names):
        g=(leg==h)&(dep>0.)
        pocket[name]=dict(nodes=int(g.sum()),pressure_N=float(normal[g].sum()*n0),axial_N=float(fz[g].sum()*n0))
    # Verify that the energy derivative agrees with the signed axial force.
    step=1.e-7
    Eplus=z.eval(x,D+step,False)[0]
    Eminus=z.eval(x,D-step,False)[0]
    gradient=(Eplus-Eminus)*.5/step
    assert abs(gradient-curve[i,1])<2.e-5,(gradient,curve[i,1])
    # Store a section with the arclength-connected perimeter for inspection.
    walk=dict(map(tuple,z.boundary));order=[next(iter(walk))]
    while walk[order[-1]]!=order[0]:order.append(walk[order[-1]])
    assert len(order)==len(walk)
    np.savetxt(result/('唇口形变_'+tag+'.csv'),np.c_[z.x[order],x[order]],comments='',delimiter=',',fmt='%.12g',
               header='free_r_mm,free_s_mm,loaded_r_mm,loaded_s_mm')
    w=dep>0.
    np.savetxt(result/('唇口压力_'+tag+'.csv'),np.c_[y[w],dep[w],n[w],normal[w],fz[w],leg[w]],comments='',delimiter=',',fmt='%.12g',
               header='r_mm,s_mm,overstep_mm,n_radial,n_axial,normal_per_lip_N,axial_per_lip_N,segment_index')
    q=dict(tag=tag,load_case='minimum return force' if tag!='populated' else 'loaded return control',
       restart_step=j,sample_step=i,D_mm=D,G_MPa=1.,n_lips=n0,point_count=int(w.sum()),
       max_overstep_um=float(dep.max()*1000),min_J=stats['min_J'],max_J=stats['max_J'],
       min_internal_radius_mm=float(x[:,0].min()),self_contact_energy_Nmm=stats['self_energy_Nmm'],
       max_axial_equilibrium_error_N=stats['reaction_error_N'],free_residual_N=stats['residual_N'],
       aggregate_pressure_N=float(n0*normal.sum()),aggregate_axial_plus_N=float(n0*fz[fz>0].sum()),
       aggregate_axial_minus_N=float(n0*fz[fz<0].sum()),aggregate_axial_N=float(n0*fz.sum()),
       aggregate_gradient_N=float(n0*gradient),aggregate_source_N=float(n0*curve[i,1]),segments=pocket,
       obstacle_r_and_s_minus_D_mm=z.cut.tolist())
    print(tag,q['D_mm'],q['aggregate_axial_N'],q['aggregate_gradient_N'],q['segments'])
    return q
if __name__=='__main__':dump(result/'胶唇反力分解.json',[decompose(t)for t in ('empty','socket','populated')])
