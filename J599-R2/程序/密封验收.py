"""Check mesh sensitivity, self-intersection, load work and unloading for free-aperture cells."""
from 轴对称 import *
import csv,re
from shapely.geometry import Polygon
from shapely.validation import explain_validity
from j599 import data
out=root/'验证/力学';fem=root/'构建/FEM'
def geometry_review(key):
    f=fem/key;s=json.loads((f/'curve.json').read_text());fld=np.load(f/'field.npz')
    base=fld['initial'];connected=fld['cells'];tr=fld['trace']
    geo=key.split('_');typ=geo[0];m=int(re.search(r'[0-9]+',geo[1])[0])
    t=Solid(typ,m,beta=.25,kp=12000.,vol_log=True,socket_metal='socket'in key or 'populated'in key)
    assert np.allclose(base,t.x)and np.array_equal(connected,t.q)
    h=[tr[0,0]];link=dict(tr)
    while link[h[-1]]!=h[0]:h.append(link[h[-1]])
    assert len(h)==len(tr)
    history=fld['coords'];assert len(s)==len(history)
    vol=json.loads((root/'验证/几何/零件'/('P26_lip.json' if typ=='lip' else 'S20_gasket.json')).read_text())['volume_mm3']
    if typ=='lip':
        c=B['lip_c'];h0=B['lip_funnel_start'];z=B['pin_support'];r1=B['lip_funnel_end_radius']
        r0=np.interp(c,[h0,z],[B['lip_hole_unloaded']/2,r1])
        vol+=np.pi*(z-c)*(t.unit**2-(r0*r0+r0*r1+r1*r1)/3)
    info=dict(id=key,mesh=m,vertices=len(base),elements=len(connected),points=len(s),contact_state='pin installed'if 'populated'in key else 'no plug pin',reference_mm3=vol,mesh_mm3=t.dv.sum())
    def inspect(s,history):
        alpha=(np.arange(11)+.5)/11.
        dep=[];vratio=[];fail=[]
        for i,(row,x)in enumerate(zip(s,history)):
            poly=Polygon(x[h])
            if not poly.is_valid:fail.append([i,explain_validity(poly)])
            vratio.append(poly.area*poly.centroid.x*2*np.pi/t.dv.sum())
            probes=(x[tr[:,0],None,:]*(1-alpha[None,:,None])+x[tr[:,1],None,:]*alpha[None,:,None]).reshape(-1,2)
            dep.append(float(closest(probes,t.cut,t.inside,row['D_mm'])[0].max())*1000.)
        return dict(max_overstep_um=max(dep),min_V_V0=min(vratio),max_V_V0=max(vratio),invalid=fail)
    def curve(s):
        D,F,U,J=[np.array([r[k] for r in s]) for k in ['D_mm','force_N','energy_Nmm','min_J']]
        loss=.5*(F[1:]+F[:-1])*np.diff(D)-np.diff(U)
        return dict(peak_N_at_1MPa=float(max(F)),bottom_N_at_1MPa=float(min(F)),peak_at_mm=float(D[np.argmax(F)]),end_N_at_1MPa=F[-1],
          end_energy_Nmm=U[-1],integral_Nmm=float(np.trapz(F,D)),net_dissipation_Nmm=float(loss.sum()),
          worst_local_energy_excess_Nmm=max(0.,float(-loss.min())),min_J=min(J),
          worst_force_residual_N=max(k['reaction_error_N'] for k in s),min_r_mm=min(k['inner_radius_mm']for k in s))
    info['loading']=curve(s)|inspect(s,history)
    if typ=='lip':
        info['deepest_in_bore_mm']=float(np.max([r['D_mm']for r in s]-np.min(history[:,:,1],axis=1)))
        if 'socket'in key or 'populated'in key:
            assert info['deepest_in_bore_mm']<B['cup_entry']+(B['cup_opening_d']-B['cup_throat_d'])/2+.09
    else:
        if m==4:
            archived=np.loadtxt(data/'力学/seal_ring.csv',delimiter=',',skiprows=1)
            err=max(abs(archived[:,1]-[r['force_N']for r in s]))
            assert err<.001
            info['force_check_N']=float(err)

    raw=[s]
    if (f/'unload.json').is_file():
        b=json.loads((f/'unload.json').read_text())
        ret=np.load(f/'return.npz')['coords'];d=max(1,(len(b)-1)//80);ib=list(range(0,len(b)-1,d))+[len(b)-1]
        if len(ret)==len(b):ib=list(range(len(b)))
        assert len(ret)==len(ib)
        info['unloading']=curve(b)|inspect([b[j]for j in ib],ret)
        info['cycle_loss_Nmm']=info['loading']['integral_Nmm']+info['unloading']['integral_Nmm']
        ref=fld['preloaded'] if 'populated'in key else base
        info['end_recovery_mm']=float(abs(ret[-1]-ref).max())
        if 'populated'in key:
            info['max_radial_pin_penetration_um']=1000.*max(r['pin_radial_pen_mm'] for r in b+s)
            info['initial_radial_pin_force_N_per_MPa']=s[0]['pin_radial_N']
            info['peak_radial_pin_force_N_per_MPa']=max(r['pin_radial_N']for r in b+s)
            assert info['end_recovery_mm']<1.e-5 and info['max_radial_pin_penetration_um']<.8
        raw.append(b)
    if typ=='lip':
        path=out/'自由孔网格';path.mkdir(exist_ok=True)
        with (path/(key+'.csv')).open('w')as fp:
            w=csv.writer(fp,lineterminator='\n')
            w.writerow(['direction','D_mm','reaction_N_per_MPa','strain_energy_Nmm_per_MPa','inner_r_mm','min_J','overstep_um'])
            for i,branch in enumerate(raw):
                for r in branch:w.writerow([1-2*i,*[round(r[k],10) for k in ('D_mm','force_N','energy_Nmm','inner_radius_mm','min_J')],round(r['max_pen_mm']*1000.,8)])
    return info
if __name__=='__main__':
    keys=['ring_log2','ring_log3','ring_log4','lip_empty1','lip_empty2','lip_empty3','lip_empty4','lip_empty5','lip_empty6','lip_empty7_n280','lip_empty8_n320','lip_empty9_n360','lip_empty10_n400','lip_socket3','lip_socket4','lip_socket5','lip_socket6','lip_socket7_n280','lip_socket8_n320','lip_socket9_n360','lip_socket10_n400']
    keys+=[f'lip_populated{m}_n{n}' for m,n in [(1,80),(2,120),(3,160),(4,200),(6,240),(8,320),(10,400)]]
    a=[]
    for k in keys:
        r=geometry_review(k);a.append(r);v=r['loading']
        print(k,'end',round(v['end_N_at_1MPa'],5),'loss',round(v['net_dissipation_Nmm'],5),'gap',round(v['max_overstep_um'],3),'vol',round(v['min_V_V0'],4),'invalid',len(v['invalid']),'loop',r.get('cycle_loss_Nmm'),flush=True)
    (out/'密封回线检查.json').write_text(json.dumps(a,indent=2))
    assert all(not b[t]['invalid'] and b[t]['min_J']>0. and b[t]['worst_force_residual_N']<1.e-4 for b in a for t in ['loading','unloading'] if t in b)
