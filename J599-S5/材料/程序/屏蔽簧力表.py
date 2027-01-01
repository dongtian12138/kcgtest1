"""S4-compatible reduction. Maximum interference is the radial gauge coordinate.
This approximation neglects contact migration along the deformed strip."""
from 材料参数 import *
import csv
def coverage(radius=S['Rsocket']):
    phi=np.deg2rad(np.arange(S['band_segments'])*360/S['band_segments']+S['band_pitch_phase_deg'])
    slot=np.deg2rad(np.array(S['N_angles_deg'])+90)
    w=np.arcsin(.5*np.array(S['slot_widths'])/radius)
    width=math.radians(S['band_span_deg'])
    d=np.abs((phi[:,None]-slot[None,:]+np.pi)%(2*np.pi)-np.pi)
    cut=np.maximum(0.,np.minimum(w,d+width*.5)-np.maximum(-w,d-width*.5))
    fraction=1.-cut.sum(1)/width
    assert np.all((fraction>=0)&(fraction<=1))
    return fraction
def table(p,x,radius=S['Rsocket']):
    n=coverage(radius).sum()
    D=np.linspace(7.9,11.18,821)
    # The maximum on the swept piecewise-linear profile is at a vertex or
    # at the transition from the entry chamfer to the cylindrical guide.
    b=D[:,None]-p[:,0]
    g=p[:,1]-radius-np.maximum(0,S['entry_chamfer']-b)
    e=np.maximum(0,np.where(b>=0,g,-np.inf).max(1))
    r=np.interp(D-S['entry_chamfer'],p[:,0],p[:,1])
    e=np.maximum(e,r-radius)
    assert e.max()<=x[-1,0]
    force=np.interp(e,x[:,0],x[:,1])*n
    axial=force*np.gradient(e,D)
    # Integral of the piecewise-linear spring force up to nominal closure.
    q=np.r_[x[x[:,0]<e.max(),0],e.max()]
    integ=getattr(np,'trapezoid',None) or np.trapz
    radial_work=n*integ(np.interp(q,x[:,0],x[:,1]),q)
    axial_work=integ(axial,D)
    assert abs(radial_work-axial_work)<.001
    i=np.argmax(p[:,1])
    onset=S['entry_chamfer']+np.interp(radius,p[:i+1,1],p[:i+1,0])
    return np.c_[D,e,force,axial],dict(effective_tabs=float(n),first_geometric_touch_mm=float(onset),
           maximum_free_interference_reached_D_mm=float(p[i,0]+S['entry_chamfer']),
           nominal_total_radial_N=float(force[-1]),max_elastic_ramp_N=float(axial.max()),
           full_radial_work_Nmm=float(radial_work),full_axial_elastic_work_Nmm=float(axial_work))
def save(path,v):
    np.savetxt(path,v,comments='',delimiter=',',fmt='%.12g',header='depth_mm,radial_compression_mm,normal_N,ramp_force_N')
def read_result(key):
    d=np.loadtxt(result/(key+'.csv'),delimiter=',',skiprows=1)
    return np.vstack((np.zeros((1,3)),d[:,[0,1,3]]))
def generate():
    x=np.loadtxt(data/'shield_radial.csv',delimiter=',',skiprows=1)
    q,meta=table(profile(),x)
    save(data/'shield_reduced.csv',q)
    np.savetxt(data/'shield_outline.csv',profile(),comments='',delimiter=',',fmt='%.14g',header='s_mm,outer_radius_mm')
    meta.update(coverage=coverage().tolist(),mu_working=.18,sliding_N_at_mu_018=.18*float(q[-1,2]))
    nom=tag(9.45,.107)+'_L3'
    names=[f.stem for f in sorted(result.glob('shield_*_L[1234].json'))]
    orig=np.loadtxt(data/'shield_radial_s4.csv',delimiter=',',skiprows=1)
    scan=[];levels=[]
    for key in names:
        inf=json.loads((result/(key+'.json')).read_text())
        c=inf['crest_mm'];t=inf['thickness_mm']
        xx=read_result(key)
        vals,n=table(profile(c),xx)
        if c==10.505 and t==.107:
            s=orig[:,0]
            n['S4_same_strip_max_force_difference_N']=float(abs(orig[:,1]-np.interp(s,*xx[:,:2].T)).max())
        if key==nom:
            assert abs(q-vals).max()<1.e-8
        elif key.endswith('L3'):
            save(result/(key.replace('_L3','')+'_reduced.csv'),vals)
        levels.append(dict(case=key,**n))
        for socket_d in [35.84,S['Rsocket']*2,35.99]:
            vals,n=table(profile(c),xx,socket_d/2)
            for mu in [0.,.10,.15,.18,.22]:
                N=vals[:,2]
                f=mu*N+vals[:,3]
                g=mu*N-vals[:,3]
                scan.append(dict(case=key,crest_mm=c,t_mm=t,bore_d_mm=socket_d,mu=mu,
                       radial_N=N[-1],plateau_N=g[-1],max_insertion_N=max(f),max_withdraw_N=max(g),
                       min_withdraw_N=min(g),withdraw_D1022_N=np.interp(10.22,vals[:,0],g)))
    with (result/'屏蔽簧敏感性.csv').open('w')as fp:
        w=csv.DictWriter(fp,fieldnames=list(scan[0]),lineterminator='\n');w.writeheader();w.writerows(scan)
    meta['probes']=levels
    dump(result/'屏蔽簧折算.json',meta)
    print('radial, slide, geometric first',q[-1,2],q[-1,2]*.18,meta['first_geometric_touch_mm'])
if __name__=='__main__':generate()
