"""Bake the specific assembly's mechanical parameters for a self-contained offline B4 build."""
import numpy as np,json,sys
from pathlib import Path
from 接口几何 import Model,root,read,sha
def table(Z,path,properties=None):
    defaults=dict(G_lip=1.,G_ring=1.,mu_thread=.12,mu_bearing=.08,mu_shield=.10,mu_pin=Z.B["leaf_mu"])
    if properties and set(properties)-set(defaults):raise ValueError('unsupported material key')
    prm={**defaults,**(properties or {})}
    for key,v in prm.items():
        if not np.isfinite(v)or v<0 or (key.startswith('mu')and v>=1):raise ValueError(key)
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
    out.append('inline constexpr bool deutsch='+('true' if Z.te else'false')+';')
    out.append('inline constexpr int pairs='+str(Z.npairs)+';')
    add('shoulder',S['shoulder']);add('touch',S['seal_initial']);add('half',Z.half)
    add('collar',L['collar_radius']if Z.te else .5*(S['nut_lip_r']+S['collar_r'][0]))
    add('thread_mu',prm['mu_thread']);add('bearing_mu',prm['mu_bearing']);add('band_mu',prm['mu_shield']);add('shaft_mu',prm['mu_pin'])
    add('g_ring',prm['G_ring']);add('g_lip',prm['G_lip'])
    add('tip',B['pin_z']);add('flat',B['pin_tip_flat_d']/2);add('shaft',B['pin_d']/2);add('arc',B['pin_tip_arc_radius'])
    add('tip_land',B['pin_z']+np.sqrt(B['pin_tip_arc_radius']**2-(B['pin_tip_arc_radius']-B['pin_d']/2+B['pin_tip_flat_d']/2)**2))
    for k in ['entry_d','bore_d','socket_face','land','cup_entry','cup_opening_d','cup_throat_d','lip_a','pin_support']:add(k,B[k])
    add('guide_r',S['Rsocket']);add('chamfer',S['entry_chamfer'])
    add('seal_radius',.5*(S['seal_r_inner']+S['Rguide']))
    add('base_per_radian',2*np.pi/L['count']);add('teeth',L['count'])
    add('clutch_mu',L.get('mu',.16));add('cam_radius',19.58 if Z.te else .5*(L['face_ri']+L['face_ro']))
    add('ramp',L.get('broad_fraction',.5));add('cam_height',L.get('height',.0))
    add('preload',.55 if not Z.te else 0.)
    add('te_z0',L.get('blade_stations',[0.,0.])[0]);add('te_z1',L.get('blade_stations',[0.,0.])[1])
    if Z.te:
        m=load('ratchet')
        uniform('drive',m[:,[1,6,8]])
        uniform('wave',[[0,0],[0,0]]);add('wave0',0.);add('wavei',1.)
        add('stop_k',0);add('stop_clear',0)
        z=load('shield_outline')
    else:
        uniform('drive',np.zeros((3,3)))
        fit('wave',load('spring')[:,[0,1,9]],360)
        r=read(main/'washer.json');add('stop_k',r['k_N_mm']);add('stop_clear',r['clearance_mm'])
        z=np.array([[8.12,17.682],[8.232,17.769],[8.805,17.949],[9.363,18.09],[9.932,18.181],[10.505,18.22],
              [11.078,18.212],[11.649,18.15],[12.21,18.04],[12.76,17.879],[13.319,17.59],[13.488,17.515]])
    # Sufficient samples for contact on the curved strip. Keep the true apex.
    if Z.te:
        k=np.unique(np.r_[np.arange(0,len(z),9),len(z)-1,np.argmax(z[:,1])])
        z=z[k]
    uniform('emi',z)
    radial=load('shield')
    # Use the same finite increment derivative of the axial entry profile
    # as the nonlinear unit test, preserving its integrated elastic work.
    deriv=np.gradient(radial[:,1],radial[:,0])
    fit('ramp_slope',np.c_[radial[:,0],deriv],len(deriv)-1)
    # Coverage integral of the finite-width strip at the nominal key position.
    w0=np.arcsin(.5*np.array(S['slot_widths'])/S['Rsocket'])
    a0=np.deg2rad(np.array(S['N_angles_deg'])+90.)
    b0=7.45*np.pi/180.
    scale=0.
    for u in np.deg2rad(np.arange(36)*10.+5):
        d0=np.abs((u-a0+np.pi)%(2*np.pi)-np.pi)
        scale+=1.-np.maximum(0.,np.minimum(w0,d0+b0*.5)-np.maximum(-w0,d0-b0*.5)).sum()/b0
    add('coverage_scale',radial[-1,2]/np.interp(radial[-1,1],*load('shield_radial')[:,:2].T)/scale)
    a=load('shield_radial')
    if a[0,0]>0:a=np.vstack([np.zeros(3),a])
    fit('shield',a[:,:2],360)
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
    chip=root/'模型/双槽22D.npz'
    if Z.npairs:
        u=read(root/'验证/双槽表.json')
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
    return dict(terminal_sha256=sha(chip)if Z.npairs else None,axis_moment=sha(main/'pin_arm.csv')if Z.npairs else None,variant=Z.variant,material=prm,config=sha(Z.model/'spec.json'),lip=sha(main/('lip_'+Z.tag+'.csv')),sha256=sha(path))
