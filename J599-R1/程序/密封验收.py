"""Independent polygon, energy, penetration and mesh checks. Replaceable material scale."""
from 轴对称 import *
import csv
from shapely.geometry import Polygon
from shapely.validation import explain_validity
from j599 import data
out=root/'验证/力学'
def inspect(part,m,form="r",publish=False):
    f=root/'构建/FEM'/(part+'_'+form+str(m))
    a=json.loads((f/'curve.json').read_text());fld=np.load(f/'field.npz')
    x=fld['initial'];coords=fld['coords'];conn=fld['cells'];tr=fld['trace']
    model=Solid(part,m,beta=.25,kp=12000.,vol_log=(form=="log"))
    assert np.allclose(x,model.x) and np.array_equal(conn,model.q)
    h=[tr[0,0]];links=dict(tr)
    while links[h[-1]]!=h[0]:h.append(links[h[-1]])
    assert len(h)==len(tr)
    D,L,E=[np.array([r[k] for r in a]) for k in ['D_mm','force_N','energy_Nmm']]
    vol={p:json.loads((root/'验证/几何/零件'/(p+'.json')).read_text())['volume_mm3'] for p in ['P26_lip','S20_gasket']}
    if part=='lip':
        c=B['lip_c'];f0=B['lip_funnel_start'];H=B['pin_support']
        r1=B['lip_funnel_end_radius'];r0=np.interp(c,[f0,H],[B['pin_d']/2,r1])
        v=vol['P26_lip']+np.pi*(H-c)*(model.unit**2-(r0*r0+r0*r1+r1*r1)/3)
    else:v=vol['S20_gasket']
    clearance=[];inter=[];volumes=[]
    # Non-quadrature probes: 19 stations on each boundary segment
    alpha=(np.arange(19)+.5)/19.
    for j,r in enumerate(coords):
        poly=Polygon(r[h])
        if not poly.is_valid:inter.append([j,explain_validity(poly)])
        volumes.append(poly.area*poly.centroid.x*2*np.pi)
        probes=(r[tr[:,0],None,:]*(1-alpha[None,:,None])+r[tr[:,1],None,:]*alpha[None,:,None]).reshape(-1,2)
        dep=closest(probes,model.cut,model.inside,D[j])[0]
        clearance.append(float(dep.max()))
    vratio=np.array(volumes)/model.dv.sum()
    net=float(np.sum(.5*(L[:-1]+L[1:])*np.diff(D)))
    energy_err=abs(net-E[-1])/E[-1]
    report=dict(model=part,law=form,mesh=m,Q1=len(conn),nodes=len(x),increments=len(D)-1,reference_mm3=v,mesh_mm3=model.dv.sum(),
                initial_volume_error=abs(v-model.dv.sum())/v,polygon_failures=inter,
                max_integration_gap_um=1000*max(r['max_pen_mm'] for r in a),
                max_boundary_overstep_um=1000*max(clearance),min_Jacobian=min(r['min_J'] for r in a),min_V_V0=float(vratio.min()),
                min_self_gap_um=min(r['self_gap_mm'] for r in a)*1000,peak_N_at_1MPa=float(max(L)),
                final_N_at_1MPa=float(L[-1]),energy_Nmm=float(E[-1]),integrated_Nmm=net,work_relative_error=energy_err,
                max_force_residual_N=max(row['reaction_error_N'] for row in a),outer_boundary='periodic radial roller' if part=='lip' else 'pocket')
    print(part,m,'self',len(inter),'loads %.4f/%.4f'%(max(L),L[-1]),'work error',round(energy_err,6),
          'boundary um',round(report['max_boundary_overstep_um'],3),'Jmin',round(report['min_Jacobian'],5),flush=True)
    assert not inter and min(vratio)>0.93 and report['min_Jacobian']>0 and report['max_force_residual_N']<1.e-4
    assert abs(v/model.dv.sum()-1)<.01 and energy_err<.01
    if (m==4 and form=="r") or publish:
        dest=data/'力学'/('seal_'+part+('' if publish else '_'+form)+'.csv')
        with dest.open('w') as fp:
            w=csv.writer(fp);w.writerow(['gauge_D_mm','normal_N_per_MPa','stored_Nmm_per_MPa','minJ','boundary_um'])
            w.writerows(zip(D,L,E,[r['min_J'] for r in a],np.array(clearance)*1000))
        idx=np.arange(0,len(a),max(1,(len(a)-1)//40))
        # Display only. Use the actual deformed boundary, not a scaled image.
        compact=dict(cut=model.cut.tolist(),station=D[idx].round(6).tolist(),load=L[idx].round(5).tolist(),
           outline=coords[idx][:,h,:].round(5).tolist(),mesh=m)
        if publish:(root/'构建/mesh'/(part+'.json')).write_text(json.dumps(compact,separators=(',',':')))
    return report
def main():
    checked=[]
    for part in ['lip','ring']:
        for form in ['r','log']:
            levels=(2,3,4,5) if (part=='lip' and form=='log') else (2,3,4)
            for m in levels:checked.append(inspect(part,m,form,publish=(form=='log' and m==levels[-1])))
    (out/'密封检查.json').write_text(json.dumps(checked,indent=2))
if __name__=='__main__':main()

