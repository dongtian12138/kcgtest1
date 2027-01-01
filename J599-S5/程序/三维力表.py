"""Bake all three installed sets directly from the model's mechanical tables."""
from pathlib import Path
from types import SimpleNamespace
import json,hashlib,sys,numpy as np
def sha(p):
 with p.open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def build_for(root,k,target):
    d=root/'模型';spec=read(d/'spec.json');S=spec['shell'];a=spec['assemblies'][k]
    z=SimpleNamespace(model=d,variant=k,npairs=a['pairs'],te=False,tag=a['tag'],B=spec['contact'],S=S,L=spec['ratchet'],half=S['ring_free_travel']/2)
    return table(z,target)
def table(Z,path,properties=None):
    config=read(Z.model/'spec.json');prm=config['mechanics']
    if properties is not None:raise ValueError('regenerate from the frozen specification')
    main=Z.model/'力学';S=Z.S;B=Z.B;L=Z.L
    out=['#pragma once','#include <cstring>','#include <cmath>','#include <algorithm>','#include <stdexcept>','namespace article {']
    def add(k,v):out.append('inline constexpr double '+k+' = '+format(v,'.15g')+';')
    def uniform(k,t):
        a=np.asarray(t,dtype=float)
        assert len(a)>=2 and a.ndim==2 and np.isfinite(a).all()
        lines=','.join('{'+','.join('%.12g'%q for q in r)+'}' for r in a)
        out.append(f'inline constexpr double {k}[{len(a)}][{a.shape[1]}]={{'+lines+'};')
    def load(k):return np.loadtxt(main/(k+'.csv'),delimiter=',',skiprows=1)
    def fit(k,v,n=800):
        x=np.linspace(v[0,0],v[-1,0],n+1)
        a=np.stack([np.interp(x,v[:,0],q)for q in v[:,1:].T],1)
        uniform(k,a);add(k+'0',x[0]);add(k+'i',1/(x[1]-x[0]))
    out.append('inline constexpr bool deutsch=false;')
    out.append('inline constexpr int pairs='+str(Z.npairs)+';')
    add('shoulder',S['shoulder']);add('touch',S['seal_initial']);add('half',Z.half)
    a,b=S['nut_lip_r'],S['collar_r'][0]
    add('collar',(2./3.)*(b*b+a*b+a*a)/(b+a))
    add('bore_mu',prm['mu_bore']);add('front_z',S['nut_inner_flange'][0]);add('rear_z',L['rear_stop_range'][0])
    add('nut_izz',read(Z.model/'mass.json')['cad']['ring']['I_com_kg_mm2'][2][2])
    add('damping_ratio',prm['ratio']);add('shear_ratio',prm['tangential'])
    for n in ('k_bearing','k_thread','k_stop','k_cam'):add(n,prm[n])
    assert L['count']==4 and L['pre']==0 and not Z.te
    add('thread_mu',prm['mu_thread']);add('bearing_mu',prm['mu_bearing']);add('band_mu',prm['mu_shield']);add('shaft_mu',prm['mu_pin'])
    add('g_ring',prm['G_ring']);add('g_lip',prm['G_lip'])
    add('tip',B['pin_z']);add('flat',B['pin_tip_flat_d']/2);add('shaft',B['pin_d']/2);add('arc',B['pin_tip_arc_radius'])
    add('tip_land',B['pin_z']+np.sqrt(B['pin_tip_arc_radius']**2-(B['pin_tip_arc_radius']-B['pin_d']/2+B['pin_tip_flat_d']/2)**2))
    for k in ['entry_d','bore_d','socket_face','land','cup_entry','cup_opening_d','cup_throat_d','lip_a','pin_support']:add(k,B[k])
    add('guide_r',S['Rsocket']);add('chamfer',S['entry_chamfer'])
    add('seal_radius',.5*(S['seal_r_inner']+S['Rguide']))
    add('base_per_radian',2*np.pi/L['count']);add('teeth',L['count'])
    add('clutch_mu',prm['mu_cam']);add('cam_radius',L['radius']);add('cam_height',L['height'])
    add('cam_phase',np.radians(L['phase_deg']));width=np.radians(L['half_width_deg'])
    cap=np.radians(L.get('crest_half_deg',0.));blend=np.radians(L.get('crown_blend_deg',0.))
    assert cap>=0. and blend>=0. and width>=cap+blend and width>cap
    add('cam_slope',L['height']/(width-cap-.5*blend));add('cam_width',width)
    add('crest_half',cap);add('crown_blend',blend);add('band_crest',S['band_crest_mm'])
    t=np.load(main/'shield_moving.npz',allow_pickle=False);f=t['values'];y=t['offset_mm'];x=t['D_mm'];valid=t['valid']
    assert f.shape==(len(y),len(x),4) and valid.shape==f.shape[:2]
    assert np.allclose(np.diff(x),x[1]-x[0])and np.allclose(np.diff(y),y[1]-y[0])
    assert np.isfinite(f).all()and np.all(f[:,:,:2]>=-1.e-8)
    out.append(f'inline constexpr int strip_nd={len(x)},strip_ny={len(y)};')
    add('strip_d0',x[0]);add('strip_di',round(1/(x[1]-x[0]),8))
    add('strip_y0',y[0]);add('strip_yi',round(1/(y[1]-y[0]),8))
    # Convert each byte to an octal escape so embedded zeroes and adjacent
    # decimal digits cannot change the literal. Pressure table has no pointers.
    lut=np.array([('\\%03o'%i).encode()for i in range(256)],dtype='S4')
    for arr,key in [(f[:,:,:3].astype('<f4'),'strip_values'),(valid.astype('u1'),'strip_valid')]:
        payload=lut[arr.ravel().view('u1')].tobytes()
        out.append(f'alignas(16) inline constexpr char {key}[]=')
        for j in range(0,len(payload),4096):out.append('"'+payload[j:j+4096].decode('ascii')+'"')
        out.extend([';',f'static_assert(sizeof({key})=={arr.nbytes+1});'])
    fit('annulus',load('seal_ring')[:,:2],400)
    fit('lip',load('lip_'+Z.tag)[:,[0,1,3]],len(load('lip_'+Z.tag))-1)
    # Evaluate real coverage of a strip against the five groove angles.
    phi=np.deg2rad(np.array(S['N_angles_deg'])+90.)
    w=np.arcsin(.5*np.array(S['slot_widths'])/S['Rsocket'])
    uniform('keyway',np.c_[np.cos(phi),np.sin(phi),w])
    key=np.loadtxt(Z.model/'contacts.csv',delimiter=',',skiprows=1,usecols=(3,4))
    uniform('axes',key);assert len(key)==128
    pin=np.loadtxt(main/'FE/pin_C.csv',delimiter=',',skiprows=1)
    kin=np.array(read(main/'FE/pin_info.json')['stations_mm'])
    # Compliance at an arbitrary station follows from work-conjugate interpolation.
    xy=np.linspace(B['pin_z'],B['pin_support'],513);W=np.zeros((len(xy),len(kin)+1))
    arr=np.r_[kin,B['pin_support']]
    for i,a in enumerate(xy):
        j=min(len(arr)-1,max(1,np.searchsorted(arr,a)));l=(a-arr[j-1])/(arr[j]-arr[j-1]);W[i,j-1:j+1]=[1.-l,l]
    K=W[:,:-1]
    fit('bend',np.c_[xy,np.einsum('ij,jk,ik->i',K,pin,K)],512)
    # Embed little-endian float bytes so the native build retains one content
    # hash and one relocatable library. No runtime file access or alias cast.
    if sys.byteorder!='little':raise RuntimeError("little-endian host required")
    chip=main/'双槽22D.npz'
    if Z.npairs:
        u=read(Z.model.parent/'验证/来源/双槽表.json')
        assert u['sha256']==sha(chip)
        for k,digest in u['tables'].items():assert digest==sha(main/k),k
        for k,v in u['contact'].items():
            if k!='engaged_pairs' and B.get(k)!=v:raise ValueError('different terminal: '+k)
        with np.load(chip,allow_pickle=False)as f:
            V=f['forces'];D,R,A=[f[k]for k in ('d','r','a')]
        assert V.dtype==np.dtype('<f4') and V.shape==(len(D),len(R),len(A),3,4)
        assert np.isfinite(V).all()
        K=u['radial_stiffness_N_mm']
    else:
        V=np.zeros((2,2,2,3,4),dtype='<f4');D=R=A=[0.,1.];K=1.
    # At r=0 the 3-D equations reduce exactly to the smaller continuous
    # tangent solution. Put its native depth grid on this symmetry boundary.
    if Z.npairs:
        pin=load('pin');arm=load('pin_arm')
        assert np.allclose(pin[:,0],arm[:,0]) and np.allclose(np.diff(pin[:,0]),.0005)
        uniform('central_port',np.c_[pin[:,1:3]*.5,arm[:,1]])
        add('central_min',pin[0,0]);add('central_inv',1./np.median(np.diff(pin[:,0])))
    else:
        uniform('central_port',np.zeros((2,3)))
        add('central_min',1.);add('central_inv',1.)
    add('jaw_k',K); add('post_start',B['leaf_end']);add('post_radius',B['leaf_base_r'])
    for name,grid in [('depths',D),('radial_grid',R),('angles',A)]:
        out.append('inline constexpr double '+name+'[]={'+','.join('%.16g'%v for v in grid)+'};')
    out.append('static_assert(sizeof(float)==4);')
    out.append('alignas(16) inline constexpr char forces[]=')
    enc=np.array([('\\%03o'%i).encode() for i in range(256)],dtype='S4')
    encoded=enc[V.ravel().view('u1')].tobytes()
    for i in range(0,len(encoded),4096):out.append('"'+encoded[i:i+4096].decode('ascii')+'"')
    out.append(';')
    out.append('static_assert(sizeof(forces)=='+str(V.nbytes+1)+');')
    out.append('''template<int W>inline double interpolate(const double (*x)[W],int N,double q,int k){
    if(k<0||k>=W||!std::isfinite(q))throw std::runtime_error("invalid constitutive-table column or abscissa");
    if(q<0.)return 0.;
    if(q>=N-1)return x[N-1][k];
    int j=int(q);return x[j][k]+(q-j)*(x[j+1][k]-x[j][k]);
}
template<int N,int W>inline double at(const double (&x)[N][W],double q,int k=0){
    return interpolate<W>(x,N,q,k);
}
}''')
    path.write_text('\n'.join(out)+'\n')
    return dict(shield_sha256=sha(main/'shield_moving.npz'),lut_dims=[len(y),len(x)],terminal_sha256=sha(chip)if Z.npairs else None,axis_moment=sha(main/'pin_arm.csv')if Z.npairs else None,variant=Z.variant,material=prm,config=sha(Z.model/'spec.json'),lip=sha(main/('lip_'+Z.tag+'.csv')),sha256=sha(path))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True);args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    for k in 'ABC':
        out=args.dest/k/'physics';out.mkdir(exist_ok=True,parents=True)
        h=build_for(root,k,out/'mate_tables.hpp')
        if h['sha256']!=sha(root/'装配'/k/'physics/mate_tables.hpp'):raise ValueError('native material differs '+k)
        print(k,h['sha256'])
