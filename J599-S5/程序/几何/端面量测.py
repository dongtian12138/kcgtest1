"""从回读 STEP 沿 +s 求交，经两面最小间距直接取得配对后程。
角度用度，采用与动力学独立的离散支持线计算。
"""
from 锁止总成 import *
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.gp import gp_Pnt,gp_Dir,gp_Lin
P=L['phase_deg']; A=L['period_deg']; omega=L['half_width_deg']
class Probe:
    def __init__(self,s,bounds):
        self.cam=IntCurvesFace_ShapeIntersector()
        self.cam.Load(s.wrapped,1.e-8)
        self.bounds=bounds
    def sample(self,r,q):
        q=radians(q)
        self.cam.Perform(gp_Lin(gp_Pnt(r*cos(q),r*sin(q),0.),gp_Dir(0.,0.,1.)),*self.bounds)
        p=[self.cam.Pnt(i+1).Z()for i in range(self.cam.NbPnt())]
        if not p or max(p)-min(p)>1.e-5:raise ValueError((r,degrees(q),p))
        return min(p)
def measure():
    stop=load('P26_rear_stop')
    nut=load('P26_coupling_ring')
    ps=Probe(stop,(19.4,19.9))
    pf=Probe(nut,(18.30,18.80))
    assert abs(omega-(2.*a_deg()+lam+W))<1.e-10
    assert abs(L['crest_half_deg']-2.*a_deg())<1.e-10
    assert abs(L['crown_blend_deg']-2.*lam)<1.e-10
    records=[]; profile_err=[]; convolution_err=[]; symmetry=[]; scans=[]
    for j in range(L['count']):
        mid=A*j
        for radius in (19.56,20.4,21.24):
            ds=.01
            q=np.arange(-600,601)*ds
            a=np.asarray([ps.sample(radius,mid+P+x)for x in q])
            b=np.asarray([pf.sample(radius,mid+x)for x in q])
            assert abs(a.min()-19.50)<1e-7 and abs(b.max()-18.70)<1e-7
            ae=np.max(abs(a-(19.50+np.minimum(.25,loss(q)))))
            be=np.max(abs(b-(18.70-np.minimum(.35,loss(q)))))
            profile_err.extend((float(ae),float(be)))
            offsets=np.arange(-500,501,2)
            direct=np.array([np.min(a[:-u]-b[u:]) if u>0 else np.min(a[-u:]-b[:u]) if u<0 else np.min(a-b)for u in offsets])
            approx=limit(offsets*ds)
            err=np.max(abs(direct-approx))
            symmetry.append(float(np.max(abs(direct-direct[::-1]))))
            convolution_err.append(float(err))
            for theta,z1,z2 in zip(q,a,b):
                records.append(dict(lobe=j,radius_mm=radius,profile_angle_deg=round(theta,5),stop_s=z1,follower_s=z2))
            if radius==20.4 and j==0:
                for x,d,g in zip(offsets*ds,direct,approx):
                    scans.append(dict(relative_angle_deg=round(x,5),step_limit_mm=d,formula_limit_mm=g,delta_um=(d-g)*1.e3))
            print('面交',j,radius,ae,be,err,flush=True)
    assert max(profile_err)<1.e-5 and max(convolution_err)<1.e-5
    savecsv(report/'端面STEP取样.csv',records)
    savecsv(report/'端面配对误差.csv',scans)
    verification=[]
    crest=L['crest_half_deg']
    for u in np.unique(np.round([0.,.2,crest,crest+.05,.81,1.45,2.10,crest+2*lam,omega-.15,omega,omega+.15,7.],7)):
        for sign in ((-1.,1.)if u else (1.,)):
            x=float(limit(sign*u))
            for press in (-.0005,.020):
                pair=rotation(nut,P-sign*u)
                v=common(axial(pair,x+press),stop)
                assert (v<1.e-6 if press<0. else v>1.e-4),(u,press,v)
                verification.append(dict(relative_angle_deg=u*sign,limit_mm=x,indentation_mm=press,overlap_mm3=v))
    savecsv(report/'配坡接触正反检具.csv',verification)
    tight=L['tight_nominal_deg'];events=[]
    for sign in (-1,1):
        offsets=np.linspace(0.,360.,360001)
        gap=limit(tight+sign*offsets+P)
        entry=offsets[np.flatnonzero((gap[1:]<free-1.e-10)&(gap[:-1]>=free-1.e-10))+1]
        assert len(entry)==4 and np.max(abs(np.diff(entry)-A))<.002
        for j,z in enumerate(entry):
            branch=round((tight+sign*z+P)/A)
            center=sign*(branch*A-P-tight)
            start=center-omega
            assert abs(start-z)<.00101
            events.append(dict(direction='CCW'if sign<0 else'CW',order=j+1,
                entry_from_tight_deg=start,crest_start_deg=center-crest,crest_center_deg=center,
                crest_end_deg=center+crest,exit_from_tight_deg=center+omega))
    out=dict(source_step={k:sha(components/(k+'.step'))for k in ('P26_rear_stop','P26_coupling_ring')},
        method='四组凸面×三半径各自取轴向交点。每 0.01° 取样，逐 0.02° 直接平移数组取两面最小净空，再同解析式比较。',
        profile='两面真平顶，等角斜率。通过二次曲线衔接平顶与直坡。对称凸下降量取极小，位于两中心线中点。',
        face_half_land_deg=a_deg(),face_land_at_mean_mm=top,face_transition_deg=lam,mean_radius_mm=R,
        effective_half_width_deg=omega,crest_half_deg=crest,full_crest_width_deg=crest*2,
        slope_mm_deg=k,min_limit_mm=float(limit(0.)),max_limit_mm=float(limit(45.)),
        step_face_samples=2*len(records),paired_steps_per_radius=len(scans),max_step_profile_error_mm=max(profile_err),
        max_step_paired_limit_error_mm=max(convolution_err),max_asymmetry_mm=max(symmetry),
        solid_controls=len(verification),min_positive_overlap_mm3=min(v['overlap_mm3']for v in verification if v['indentation_mm']>0),
        unguarded_cycle_events=events,
        note='紧端后第一个凸面经过时后止推尚未加载。几何位置不等于可感知停顿。105° 入坡是选相基准，未用作检验中独立预测。')
    dump(report/'端面角程.json',out)
    print(len(records),max(profile_err),max(convolution_err),flush=True)
if __name__=='__main__':measure()
