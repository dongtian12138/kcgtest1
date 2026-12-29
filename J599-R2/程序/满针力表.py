"""Publish the continuous on-axis press-fit profile, off-axis cross-checks and FE provenance."""
from j599.axial_pin import station,B,np,math,z
from j599 import config,data,read_axes
from j599.pair import cell,axial
from pathlib import Path
import csv,json,hashlib
root=data.parent;F=root/'验证/力学';out=data/'力学'
def fe():
    a={}
    for part in ['pin','leaf']:
        run=[json.loads((F/(part+'_L%d.json'%i)).read_text())for i in range(1,5)]
        s=run[-1]
        assert s['sha256']==hashlib.sha256((data/'备选/插针'/s['source']).read_bytes()).hexdigest()
        delta={}
        for k in run[:-1]:
            check=np.interp(k['stations_mm'],s['stations_mm'],s['K_N_per_mm'])
            delta[k['name']]=float(np.max(abs(k['K_N_per_mm']/check-1)))
        a[part]=dict(max_k_rel_vs_L4=delta,stations_mm=s['stations_mm'],k_N_mm=s['K_N_per_mm'],
          nodes=s['nodes'],elements=s['elements'],min_mesh_quality=s['min_SICN'],reciprocity=s['max_reciprocity_relative'],
          max_rf_err_N=s['max_force_balance_error_N'])
        assert delta[part+'_L3']<.01
    return a
def generate():
    meta=fe()
    d=np.linspace(11.28,12.48,2401)
    x=[station(i) for i in d]
    labels=['D_mm','leaf_N','elastic_N','energy_Nmm','avg_slope','drag_in_N','drag_out_N','max_leaf_mm']
    values=np.array([[k[t]for t in labels] for k in x])
    np.savetxt(out/'pin.csv',values,header=','.join(labels),comments='',delimiter=',',fmt='%.13g')
    first=np.array([sum(u*v for u,v in zip(a['contact_mm'],a['loads_N'])) for a in x])
    np.savetxt(out/'pin_arm.csv',np.c_[d,first],header='D_mm,single_leaf_radial_first_moment_Nmm',
               delimiter=',',comments='',fmt='%.13g')
    k=np.vstack([b['radial_mm']for b in x])
    np.savetxt(out/'leaf_deflections.csv',np.c_[d,k],header='D_mm,'+','.join(map(str,z)),comments='',delimiter=',',fmt='%.10g')
    total=values[:,2]+values[:,5];peak=int(np.argmax(total))
    U=values[:,3];intg=np.cumsum(np.diff(d)*(values[:-1,2]+values[1:,2])*.5)
    meta['profile']=dict(note='Individual terminal pair. Working diameter, not a test pin.',count=B['count'],
        D_to_face_mm=B['pin_z']+B['socket_face'],D_first_leaf_sample_mm=float(d[np.nonzero(values[:,1]>0)[0][0]]),
        D_peak_mm=float(d[peak]),max_axial_push_N=float(total[peak]),max_128_at_equal_pose_N=float(total[peak]*B['count']),
        sliding_N=float(total[-1]),sliding_128_N=float(total[-1]*B['count']),hold_normal_both_leaves_N=float(values[-1,1]),
        full_leaf_tip_motion_mm=float(k[-1,0]),max_open_mm=float(k.max()),min_hood_clearance_mm=min(b['min_back_gap_mm']for b in x),
        max_gap_residual_mm=max(b['residual_mm']for b in x),max_integral_error_Nmm=float(max(abs(intg-U[1:]))),
        max_force_on_steady_N=max(b['leaf_N']for b in x))
    assert meta['profile']['min_hood_clearance_mm']>.03 and max(abs(intg-U[1:]))<1.e-5
    meta['gauge']={}
    ounce=4.4482216152605/16
    for v in (.0295,.0296,.0305):
        diameter=v*25.4
        y=station(13.,diameter,True)
        q=max((k['elastic_N']+k['drag_in_N'])for k in (station(dep,diameter,True)for dep in d[::3]))
        meta['gauge'][str(v)]=dict(diameter_mm=diameter,at_mu=B['leaf_mu'],withdraw_N=y['drag_out_N'],peak_entry_N=q,
            historical_min_separation_N=.7*ounce if v<.03 else None,mu_at_min=.7*ounce/y['leaf_N']if v<.03 else None,
            historical_max_entry_N=12*ounce if v>.03 else None)
    lateral=[]
    for dx in (0.,.02,.04,.05,.065,.08,.1,.15,.2,.4,.71):
        for D in (10.23,10.54,10.95,11.44,11.87,12.35,14.,15.0114):
            g=axial(D,offset=(dx,0.),ndiv=3)
            if g['blocked']:lateral.append([dx,D,1]+[None]*10);continue
            lateral.append([dx,D,0,g['leaf_sum_N'],g['bore_N'],g['hood_N'],g['backing_N'],g['lever_deflection_mm'],g['lateral_N'][0],
                           g['elastic_axial_N'],g['drag_N'],g['gap_residual_mm'],g['duality_Nmm']])
    with (F/'22D偏移.csv').open('w')as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('offset_mm,D_mm,face_blocked,leaf_N,bore_N,hood_N,backing_N,bend_mm,lateral_N,elastic_N,axial_drag_N,gap_error_mm,duality_Nmm'.split(','));w.writerows(lateral)
    assert max(r[-1]for r in lateral if not r[2])<1.e-6
    assert max(r[-2]for r in lateral if not r[2])<1.e-6 and lateral[-1][2]
    meta['lateral_note']='Small offsets only. Large eccentricity probes are flags for a blocked or overstressed model. Never taken as material allowables.'
    print(meta['profile']);print(meta['gauge'])
    (F/'满针力表复核.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
if __name__=='__main__':generate()
