"""按 STEP 有限螺旋牙实体做轴向线截面，无需外插无限长螺纹。
求场内最近轴向间隔，正值无交叠、负值有局部穿越。用分离轴算法确定测试位姿。
"""
from 实体库 import *
from j599.gauge import Clearance
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.gp import gp_Pnt,gp_Dir,gp_Lin
from functools import lru_cache
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.TopAbs import TopAbs_IN,TopAbs_OUT,TopAbs_ON
class Ray:
    def __init__(self,name,lo,hi):
        self.cad=load(name)
        self.mesh=IntCurvesFace_ShapeIntersector()
        self.mesh.Load(self.cad.wrapped,1e-8)
        self.lo,self.hi=lo,hi
        self.classifier=BRepClass3d_SolidClassifier(self.cad.wrapped)
        self.vertices=None
        self.repairs=[]
        self.mesh_id='socket' if name.startswith('S20')else'nut'
    def recover(self,r,angle,z):
        # A missing extremity can occur near a trimmed knot line. Use the tessellation only
        # to seed independent point-in-solid classification intervals. Never insert its z as STEP data.
        if self.vertices is None:
            with np.load(data/'表面/J599_contact.npz',allow_pickle=False)as m:
                part=self.mesh_id
                tri=m[part+'_v'].astype(float)[m[part+'_f']]
            self.vertices=tri
            self.bounds=(tri[:,:,:2].min(1),tri[:,:,:2].max(1))
        th=radians(angle)
        xy=np.array([r*cos(th),r*sin(th)])
        lo,hi=self.bounds
        q=np.flatnonzero(np.all((lo<=xy)&(hi>=xy),axis=1))
        crossings=[]
        for i,j,w in self.vertices[q]:
            system=np.c_[(j-i)[:2],(w-i)[:2]]
            if abs(np.linalg.det(system))<1.e-11:continue
            aa,bb=np.linalg.solve(system,xy-i[:2])
            if min(aa,bb)<0. or aa+bb>1.:continue
            h=(i+(j-i)*aa+(w-i)*bb)[2]
            if self.lo<h<self.hi:crossings.append(h)
        crossings=sorted(crossings)
        assert len(crossings)%2==0,(angle,r,crossings)
        def at(h):
            self.classifier.Perform(gp_Pnt(*xy,h),1.e-8)
            return self.classifier.State()
        answer=[]
        for u in crossings:
            nearby=[v for v in z if abs(v-u)<.010]
            if len(nearby)==1:
                answer.append(nearby[0])
                continue
            start,end=u-.018,u+.018
            aa,bb=at(start),at(end)
            assert (aa,bb) in ((TopAbs_IN,TopAbs_OUT),(TopAbs_OUT,TopAbs_IN)),(aa,bb,u)
            for _ in range(22):
                v=(start+end)*.5
                level=at(v)
                if level==TopAbs_ON:break
                if level==aa:start=v
                else:end=v
            answer.append(v)
            self.repairs.append(dict(mesh=self.mesh_id,radius_mm=r,azimuth_deg=angle,mesh_guess_mm=u,cad_classified_mm=v))
        assert len(answer)==len(crossings)
        return sorted(answer)

    @lru_cache(None)
    def z(self,r,q):
        a=radians(q)
        self.mesh.Perform(gp_Lin(gp_Pnt(r*cos(a),r*sin(a),0.),gp_Dir(0.,0.,1.)),self.lo,self.hi)
        z=sorted(self.mesh.Pnt(j+1).Z() for j in range(self.mesh.NbPnt()))
        z=[v for i,v in enumerate(z) if i==0 or abs(v-z[i-1])>1.e-6]
        if len(z)%2:z=self.recover(r,q,z)
        return list(zip(z[::2],z[1::2]))
def run(n=120):
    ext=Ray('S20_housing',-9.30,.05)
    nut=Ray('P26_coupling_ring',6.1,14.92)
    q=Clearance()
    out=[]
    cws=(17.938,96.,L['tight_nominal_deg'])
    radii=np.linspace(q.b.minor+.040,q.a.major-.040,5)
    rays=(np.arange(n)+.37381)*360./n
    for th in cws:
        lower=[i[1]for i in q.intervals(radians(th)) if 8.<i[1]<15.10][-1]
        pairs=[]
        for r in radii:
            for alpha in rays:
                es=ext.z(r,alpha)
                ns=nut.z(r,(alpha+th)%360.)
                pairs.extend((e0,e1,m0,m1,r,alpha)for e0,e1 in es for m0,m1 in ns)
        a,b,c,d,r,qaz=np.array(pairs).T
        for inc in (-.028,0.,.04,q.backlash/2.,q.backlash-.03,q.backlash,q.backlash+.025):
            D=lower+inc
            gap=np.maximum((c-D)-b,a-(d-D))
            j=int(np.argmin(gap))
            g=float(gap[j])
            reference=min(inc,q.backlash-inc)
            delta=g-reference
            print('CW',th,'offset',inc,'signed',g,'ref',reference,'error',delta,len(pairs),flush=True)
            assert abs(delta)<1.e-5,delta
            out.append(dict(cw_deg=th,sleeve_depth_mm=D,datum_offset_mm=inc,n_interval_pairs=len(pairs),
                signed_axial_clearance_mm=g,expected_from_gauge_mm=reference,delta_mm=delta,
                overlapping_interval_pairs=int(np.sum(gap< -1.e-5)),witness_radius_mm=r[j],witness_azimuth_deg=qaz[j]))
    savecsv(report/'工作牙侧STEP间隔.csv',out)
    source={k:sha(components/(k+'.step'))for k in ['S20_housing','P26_coupling_ring']}
    dump(report/'工作牙侧STEP间隔.json',dict(source=source,n_angles=n,n_radial=len(radii),
        radii_mm=radii.tolist(),phase_stations_deg=list(cws),poses=len(out),backlash_mm=q.backlash,
        fallback_step_classified_endpoints=ext.repairs+nut.repairs,max_error_mm=max(abs(r['delta_mm'])for r in out),
        note='三头牙未展平。分别从最终 STEP 提取插座与螺套同一条轴线平行射线上的有材区间。按实际角度和深度刚体变换后直接求最近轴向间隔。遇奇数交点时，用网格预估区间，再依 STEP 内外判别二分求缺失端点。有限采样不能替代每一角度的连续布尔证明。'))
if __name__=='__main__':run()
