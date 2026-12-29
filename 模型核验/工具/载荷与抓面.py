from 检具接口 import *
from 双向核验 import dump
import csv,math
sys.path.insert(0,str(J))
from j599.components import static_effort,seal,collar
from j599.lock import D
from j599.insert import array_wrench
from scipy.spatial import ConvexHull
def ramp():
    # The static fixture adds the thread and thrust parts at a known external
    # load. Sweeps are conditional on applied load, not a measured torque.
    loads=[0,2,5,10,20,40]
    rows=[]
    for N in loads:
        t=(np.arange(38400)+.5)*2*np.pi/38400
        pair=static_effort(N,D['thread_mu'],D['thrust_mu'],t)
        x=pair['tighten_Nm'];y=pair['unseat_Nm']
        a,b=abs(x-x.mean()),abs(y-y.mean())
        rows.append(dict(指定轴力N=N,旋紧平均Nm=x.mean(),旋松平均Nm=y.mean(),
            旋紧峰谷差Nm=np.ptp(x),旋松峰谷差Nm=np.ptp(y),旋紧标准差Nm=x.std(),旋松标准差Nm=y.std(),
            旋紧齿频幅值Nm=2*abs(np.fft.rfft(x)[96])/len(x),旋松齿频幅值Nm=2*abs(np.fft.rfft(y)[96])/len(y),
            去均值后镜像最大误差Nm=abs((x-x.mean())-(y-y.mean())[::-1]).max(),
            正向螺纹矩Nm=pair['screw_torque_Nm'],止推摩擦矩Nm=pair['bearing_torque_Nm']))
        assert np.ptp(x)>0 and abs(np.ptp(x)-np.ptp(y))<1e-8 and rows[-1]['去均值后镜像最大误差Nm']<1e-8
    dump(DATA/'R1同载对接.csv',rows)
    print(rows[3])
    r=[]
    for depth in (10.0,11.,12.,12.62,13.2,14.,14.605,14.90,15.0114):
        q=collar(depth,.0)
        f=seal(depth)['force_N'];lip=128*seal(depth,'lip')['force_N']
        pin=array_wrench(depth,sliding=1)['force_N']
        r.append(dict(插深mm=depth,连接环在前止推端时红线遮盖余量mm=q['red_band_cover_mm'],金属余隙mm=q['metal_gap_mm'],周边密封独立反力N=f,
            孔位胶凸台独立反力合计N=lip,满针阵列独立轴向反力N=float(pin[2]),无针阵列轴向反力N=0.))
    dump(DATA/'R1独立反力.csv',r);print(r[3])
def surface():
    m=mj.MjModel.from_binary_path(str(TEMP/'M2/原条件_1693_uniform.mjb'));geom=m.geom('nut_bound');mesh=m.mesh(int(geom.dataid[0]))
    T=np.zeros(9);mj.mju_quat2Mat(T,geom.quat)
    start=mesh.vertadr[0];v=m.mesh_vert[start:start+mesh.vertnum[0]].astype(float)@T.reshape(3,3).T+geom.pos
    hull=ConvexHull(v)
    zmin,zmax=v[:,2].min(),v[:,2].max()
    # Tangent-plane support of the collision hull. The narrow phase uses
    # the convex mesh. Compare straight sections, not the render tessellation.
    planes=hull.equations
    a=np.arange(0,360,.25)*np.pi/180
    direction=np.c_[np.cos(a),np.sin(a)]
    rows=[];radii=[]
    for z in np.linspace(zmin+.02,zmax-.02,151):
        d=planes[:,:2]@direction.T
        remaining=-planes[:,3]-z*planes[:,2]
        with np.errstate(divide='ignore'):
            R=np.where(d>1.e-10,remaining[:,None]/d,np.inf).min(0)
        assert np.isfinite(R).all() and np.all(R>=0)
        radii.append(R)
        rows.append(dict(环局部z毫米=z,最小半径mm=R.min(),平均半径mm=R.mean(),最大半径mm=R.max(),截面跨度mm=R.max()-R.min()))
    print('ring',len(v),len(hull.vertices),zmin,zmax,'shape',np.min(radii),np.max(radii))
    dump(DATA/'M2触指面截面.csv',rows)
    np.savez_compressed(TEMP/'触指截面.npz',angle=a,vertices=v,radii=radii)
    print('probe',np.round(np.array(radii).mean(1)[::10],4))
    es=[m.geom(i).name for i in range(m.ngeom) if m.geom_bodyid[i]==m.body('ring').id]
    print('ring contact geoms',es)
if __name__=='__main__':ramp();surface()
