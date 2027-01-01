"""Build axial and 3D tables; both derive from one equilibrated strip response."""
from 移动包络 import *
import hashlib,csv
h=.003
D=np.linspace(7.75,12.75,1001)
N=coverage().sum()
def axial():
    runs=[];scan=[]
    for crest,t,l in [(9.45,.107,3),(10.505,.107,3),(9.8,.107,3),(9.45,.10,3),(9.45,.115,3),(9.45,.107,2)]:
        tab=Coupled(crest,t,l)
        label=tag(crest,t)
        q,stats=grid(tab,D,0.,h=h)
        main=(crest,t,l)==(9.45,.107,3)
        row=np.c_[D,interference(D,crest=crest),N*q[:,:2]]
        if main:
            save(data/'shield_moving.csv',row)
            save(data/'shield.csv',row)
        elif l==3:save(data/(label+'_moving.csv'),row)
        F,E=row[:,2:].T
        p=np.divide(E,F,out=np.zeros_like(F),where=F>0.)
        plateau=(np.abs(F-F[-1])<1.e-6)&(abs(E)<1.e-6)
        j=np.argmin(abs(D-10.22))
        n=float(N)
        runs.append(dict(case=tab.key,crest_mm=crest,t_mm=t,effective_tabs=n,first_touch_row_D_mm=float(D[(F>0).argmax()]),
            last_change_row_D_mm=float(D[np.flatnonzero(~plateau)[-1]]),
            plateau_N=float(F[-1]),plateau_D_action_s_mm=float(q[-1,2]),
            plateau_sliding_at_mu_018_N=.18*float(F[-1]),max_elastic_ramp_N=float(max(E)),
            max_elastic_energy_Nmm=n*float(q[-1,3]),min_compression_margin_mm=float(.36-max(row[:,1])),
            D1022_radial_N=float(F[j]),D1022_elastic_N=float(E[j]),single_strip=stats))
        for mu in (0.,.10,.15,.18,.22):
            assert max(p)*mu<1
            push=F*(p+mu)/(1.-mu*p)
            pull=F*(mu-p)/(1.+mu*p)
            scan.append(dict(case=tab.key,mu=mu,plateau_N=pull[-1],push_max_N=max(push),
                  pull_max_N=max(pull),pull_min_N=min(pull),at_10_22_N=pull[j],
                  at_9_92_N=np.interp(9.92,D,pull),at_10_11_N=np.interp(10.11,D,pull)))
        print(tab.key,'plateau',F[-1],'U',runs[-1]['max_elastic_energy_Nmm'])
    dump(result/'屏蔽簧移动接触.json',runs)
    with (result/'屏蔽簧移动摩擦.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(scan[0]),lineterminator='\n');w.writeheader();w.writerows(scan)
def offline():
    tab=Coupled()
    off=np.round(np.arange(-100,101)*.005,9)
    emax=.135
    out=np.zeros((len(off),len(D),4))
    valid=np.ones(out.shape[:2],dtype=np.uint8)
    stats=[]
    for j,e in enumerate(off):
        if e<=emax:
            q,a=grid(tab,D,e,h=h)
            out[j]=q
            if a:stats.append(dict(offset_mm=float(e),**a))
            if e>0.1105:
                valid[j,:]=0
        else:
            # Beyond the free cylindrical guide gap (0.13335), a rigid coaxial
            # offset is blocked by the housing. This finite continuation keeps
            # contact solvers diagnosable outside their domain. Never report it
            # as a sampled FE response or permit this branch to count as valid.
            j0=np.argmin(abs(off-emax))
            ref=out[j0]
            ext=(e-emax)
            gain=(ref[-1,0]-out[j0-1,-1,0])/.005/ref[-1,0]
            out[j]=ref
            out[j,:,0]*=1+gain*ext
            out[j,:,3]+=ref[:,0]*ext*(1.+.5*gain*ext)
            valid[j,:]=0
    assert np.isfinite(out).all() and np.min(out[:,:,:2])>=0.
    fv=out[:,:,0];fz=out[:,:,1]
    p=np.divide(fz,fv,out=np.zeros_like(fv),where=fv>0.)
    print('slopes',p.max(),p[valid==1].max())
    bad=(p>1.)
    if bad.any():
        i,k=np.where(bad)
        print('bad pair',len(i),list(zip(off[i],D[k],p[i,k],fv[i,k]))[:10])
    q=np.loadtxt(data/'shield_moving.csv',delimiter=',',skiprows=1)
    assert np.allclose(out[100,:,:2]*N,q[:,2:],atol=1.e-9)
    tmp=build/'shield_moving.npz'
    np.savez_compressed(tmp,D_mm=D,offset_mm=off,values=out,valid=valid,fields=['Fr_N','Fz_elastic_N','s_contact_mm','U_Nmm'])
    tmp.replace(data/'shield_moving.npz')
    dump(result/'屏蔽簧离轴.json',stats)
if __name__=='__main__':
    if len(sys.argv)<2 or 'axial'in sys.argv:axial()
    if len(sys.argv)<2 or '3D'in sys.argv:offline()
