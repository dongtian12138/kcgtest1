"""Pack the radial EMI model with measured angular keyway coverage and the shared 22D insert."""
from pathlib import Path
import sys,shutil,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'模型'))
from te38999.shield import S,bs,radius,data
root=data.parent;out=root/'验证/力学';tables=data/'力学'
def process(levels=(1,2,3),lip='lip_populated10_n400'):
    levels=tuple(levels)
    x=np.linspace(0,.36,361);nom=S['band_outer_r']-S['Rsocket'];F=[];probe={}
    for k in levels:
        a=np.loadtxt(out/f'屏蔽簧压缩_L{k}.csv',delimiter=',',skiprows=1)
        d,p,b=np.vstack([np.zeros(3),a[:,[0,1,2]]]).T
        assert np.min(np.diff(d))>0 and abs(d[-1]-.36)<1.e-7 and p.min()>=0.
        v=np.interp(x,d,p);F.append(v)
        probe[str(k)]=dict(n_steps=len(a),load_at_nominal_N=float(np.interp(nom,d,p)),balance_max_N=float(abs(a[:,6]).max()),
            full_N=float(p[-1]),worst_station_error_N=float(abs(a[:,7]).max()))
    for k,f in zip(levels,F):probe[str(k)]['vs_finest_max_N']=float(abs(f-F[-1]).max())
    np.savetxt(tables/'shield_radial.csv',np.c_[d,p,b],delimiter=',',comments='',fmt='%.11g',header='stroke_mm,normal_N,root_N')
    S0=np.deg2rad(np.array(S['N_angles_deg'])+90)
    slot=2*np.arcsin(.5*np.array(S['slot_widths'])/S['Rsocket'])
    angles=np.arange(S['band_segments'])*360/S['band_segments']+5.
    phi=np.deg2rad(angles[:,None]+np.linspace(-3.725,3.725,501)[None,:])
    on=np.ones_like(phi,bool)
    for c,w in zip(S0,slot):on &=abs((phi-c+np.pi)%(2*np.pi)-np.pi)>w/2
    count=on.mean(1).sum()
    D=np.linspace(7.48,11.18,1481)
    bend=radius(np.clip(D-S['entry_chamfer'],7.67,10.28132629))-S['Rsocket']
    bend=np.maximum(0.,bend)
    assert abs(bend[-1]-nom)<1.e-7
    force=np.interp(bend,d,p)*count
    resistance=force*np.gradient(bend,D)
    np.savetxt(tables/'shield.csv',np.c_[D,bend,force,resistance],delimiter=',',comments='',fmt='%.12g',header='depth_mm,radial_compression_mm,normal_N,ramp_force_N')
    # Also keep the exact radial profile on a fine independent grid for spatial contact.
    z=np.unique(np.r_[np.linspace(7.67,13.73,244),bs])
    np.savetxt(tables/'shield_outline.csv',np.c_[z,radius(z)],delimiter=',',comments='',fmt='%.11g',header='s_mm,r_mm')
    report=dict(source='toroidal reference, TE surfaces 17–20',mesh=probe,nominal_mm=nom,segments=len(angles),
        finger_angles_deg=angles.tolist(),fraction=on.mean(1).tolist(),effective_segments=count,radial_total_N=force[-1],
        peak_axial_ramp_N=resistance.max(),mesh_choice=levels[-1])
    (out/'接地簧复算.json').write_text(json.dumps(report,indent=2))
    a=root.parent/'J599-R2/构建/FEM'/lip
    if a.is_dir()and (a/'unload.json').is_file():
        q=[[ [r['D_mm'],r['force_N'],r['energy_Nmm']]for r in json.loads((a/(g+'.json')).read_text())]for g in ['curve','unload']]
        f,g=np.array(q);g=g[::-1]
        assert np.allclose(f[:,0],g[:,0])
        vals=np.column_stack([f,g[:,1:]])
        np.savetxt(tables/'lip_populated.csv',vals,delimiter=',',comments='',fmt='%.10g',
          header='insertion_mm,load_N_MPa,load_energy_Nmm_MPa,unload_N_MPa,unload_energy_Nmm_MPa')
    elif not (tables/'lip_populated.csv').is_file():raise FileNotFoundError(a)
    print('EMI',len(angles),count,probe,'nominal radial total',force[-1],'axial',resistance.max(),'lip',lip,flush=True)
if __name__=='__main__':
    if 'dev'in sys.argv:process((1,2),'lip_populated6_n240')
    else:process()
