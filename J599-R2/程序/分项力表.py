"""Package independent quasistatic subproblems. For metal engagement, use 满针力表.py as well."""
from j599 import config,data
from pathlib import Path
import shutil,numpy as np,math,json,sys
root=data.parent;save=root/'验证/力学';path=data/'力学';F=root/'构建/FEM'
def wave():
    Q={};z=F
    for tag in ('a','b','c','d','stiff'):
        p=z/('wave_'+tag)
        if not p.exists():raise FileNotFoundError(p)
        q=np.loadtxt(p/'load.csv',delimiter=',',skiprows=1)
        desc=json.loads((p/'params.json').read_text())
        desc['computed_at_mm']=[.55,.80,1.55,1.80]
        desc['force_N']=np.interp(desc['computed_at_mm'],q[:,0],q[:,1]).tolist()
        assert np.min(q[:,1])>=0 and np.all(np.diff(q[:,0])>0)
        Q[tag]=desc
    shutil.copyfile(z/'wave_d/load.csv',save/'波垫全宽对照.csv')
    (save/'波垫交叉核对.json').write_text(json.dumps(Q,indent=2))
    print('spring, 4 meshes and penalty check',np.round([r['force_N']for r in Q.values()],4))
def seal(variant,key):
    loc=F/('lip_'+key)
    rows=[]
    for name in ['curve','unload']:
        v=json.loads((loc/(name+'.json')).read_text())
        if name=='unload':v=v[::-1]
        d=np.array([[r['D_mm'],r['force_N'],r['energy_Nmm']]for r in v])
        rows.append(d)
    a,b=rows
    assert np.allclose(a[:,0],b[:,0]) and np.max(np.abs(a[[0,-1],1]-b[[0,-1],1]))<1.e-4
    vals=np.column_stack([a,b[:,1:]])
    np.savetxt(path/('lip_'+variant+'.csv'),vals,delimiter=',',comments='',fmt='%.10g',
        header='insertion_mm,load_N_MPa,load_energy_Nmm_MPa,unload_N_MPa,unload_energy_Nmm_MPa')
    print(variant,key,a[-1],b[0])
def shield():
    # One converged nonlinear finger force curve, weighted by actual angular coverage.
    # At 0 preload the finger remains unloaded until a new root bevel is penetrated.
    S=config['shell'];n=S['band_segments'];phi=np.arange(n)*360/n+5.
    slot=np.deg2rad(np.array(S['N_angles_deg'])+90)
    realwidth=2*np.arcsin(.5*np.array(S['slot_widths'])/S['Rsocket'])
    phi=np.deg2rad(phi[:,None]+np.linspace(-3.725,3.725,301)[None,:])
    on=np.ones_like(phi,bool)
    for c,w in zip(slot,realwidth):
        on &= abs((phi-c+np.pi)%(2*np.pi)-np.pi)>w/2
    count=on.mean(1).sum()
    p=np.array([[8.12,17.682],[8.232,17.769],[8.805,17.949],[9.363,18.09],[9.932,18.181],[10.505,18.22],
          [11.078,18.212],[11.649,18.15],[12.21,18.04],[12.76,17.879],[13.319,17.59],[13.488,17.515]])
    # The maximum over a piecewise-linear strip is at a strip endpoint
    # or at the end of the entry chamfer. Work derivative gives the axial reaction.
    optical=np.loadtxt(path/'shield_radial.csv',delimiter=',',skiprows=1)
    D=np.linspace(7.9,11.18,821)
    b=D[:,None]-p[:,0]
    e=np.maximum(p[:,1]-S['Rsocket']-np.maximum(0,S['entry_chamfer']-b),0).max(1)
    e=np.maximum(e,np.interp(D-S['entry_chamfer'],p[:,0],p[:,1])-S['Rsocket'])
    force=np.interp(e,optical[:,0],optical[:,1])*count
    resistance=force*np.gradient(e,D)
    np.savetxt(path/'shield.csv',np.c_[D,e,force,resistance],delimiter=',',comments='',fmt='%.10g',header='depth_mm,radial_compression_mm,normal_N,ramp_force_N')
    (save/'屏蔽簧折算.json').write_text(json.dumps(dict(segments=n,supported=count,coverage=on.mean(1).tolist(),max_radial_N=max(force),max_axial_elastic_N=max(resistance)),indent=2))
    print('shield',count,force.max(),resistance.max())
if __name__=='__main__':
    from 支承标定 import main as support
    wave();support();shield()
    seal('empty',sys.argv[1] if len(sys.argv)>1 else 'empty10_n400')
    seal('socket',sys.argv[2] if len(sys.argv)>2 else 'socket10_n400')
    seal('populated',sys.argv[3] if len(sys.argv)>3 else 'populated10_n400')
