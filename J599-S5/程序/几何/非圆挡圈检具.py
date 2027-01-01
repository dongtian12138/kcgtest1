"""用钳孔处两点受力后的弧线形变，单独核对开口挡圈安装和取出。
不以正圆近似包代替钳孔力作用后的非圆形变包。"""
from 锁止总成 import *
from 挡圈弹性 import section
def check():
    nominal=read(mechanics/'挡圈装拆复核.json')['nominal']
    force=nominal['force_per_tip_N']
    shape=[section(f)[0]for f in np.linspace(0.,force,85)]
    # Enlarge both annular bounds by 1 µm, well above angular integration refinement error.
    bound=.001
    take=shape[-1]['min_inner_mm']-bound
    ri=min(v['min_inner_mm']for v in shape)-bound
    ro=max(v['max_outer_mm']for v in shape)+bound
    wi=min(v['tool_hole_radius_position_mm']for v in shape)-.30-bound
    wo=max(v['tool_hole_radius_position_mm']for v in shape)+.30+bound
    lo,hi=L['snap_station']
    d=.0075
    stage={'沿轴插入及反向抽出':ann(take,ro,lo-d,34.),
           '径向缩放与重新定心':ann(ri,ro,lo-d,hi-d),
           '钳尖通路':ann(wi,wo,lo+.05,33.)}
    fixtures={'主壳':load('P26_housing'),'尾牙':load('P26_rear'),'螺套':load('P26_coupling_ring'),
              '前移0.015的止推环':axial(load('P26_rear_stop'),-.015)}
    rows=[]
    for job,block in stage.items():
        for label,s in fixtures.items():
            v=common(block,s)
            assert v<1.e-6,(job,label,v)
            rows.append(dict(action=job,opposing=label,overlap_mm3=v))
    n,fields=section(force)
    a,x,y,theta,rin,rout,m=fields
    # Discretized deployed ring. Preserve the hole centres and lap at 0.65 mm depth.
    # The cutter is a conservative 0.3 mm radius pin at the hole axes.
    samples=np.r_[np.arange(0,len(x)-1,3),len(x)-1]
    t=(L['snap_r'][1]-L['snap_r'][0])*.5
    def half(sign):
        xx=x[samples]+sign*t*np.sin(theta[samples])
        yy=y[samples]-sign*t*np.cos(theta[samples])
        half_pts=np.c_[xx,yy]
        return np.r_[half_pts[::-1]*[1.,-1.],half_pts[1:]]
    pts=np.r_[half(-1.),half(1.)[::-1]]
    pts=[(float(q[0]),float(q[1]))for q in pts]
    ring=cq.Workplane('XY',origin=(0,0,lo-d)).polyline(pts).close().extrude(hi-lo).val()
    idx=int(np.argmin(abs(a-radians(L['snap_hole_angle_deg']))))
    holes=[cyl(.5*L['snap_tool_d'],lo-.05,hi+.05).translate((x[idx],s*y[idx],0.)) for s in (-1.,1.)]
    ring=checked(ring.cut(*holes).clean())
    pins=[cyl(.30,lo+.05,27.).translate((x[idx],s*y[idx],0.))for s in (-1.,1.)]
    pinvol=sum(common(ring,p)for p in pins)
    assert pinvol<1.e-6,pinvol
    # Without re-centring, the diametrically opposite end cannot clear the journal.
    # Translate over an axial length that straddles the land rather than the groove.
    shifted=ring.translate((n['center_x_mm'],0.,.68))
    witness=common(shifted,fixtures['主壳'])
    assert witness>1.e-4,witness
    info=dict(curve_model='取开口环对称的钳孔变形曲线，85 个加载帧，双向平移扫掠、收口变形、钳尖分别做保守径向包络与实体求交。单独检查钳尖及不重新定心的阳性。',
       opening_samples=len(shape),radial_pad_mm=bound,min_deployed_radius_mm=take,max_swept_radius_mm=ro,
       min_swept_radius_in_groove_mm=ri,minimum_radial_gap_to_pocket_mm=U['pocket_r']-ro,
       min_hub_gap_mm=take-L['hub_radius'],recenter_mm=n['center_x_mm'],pin_nominal_clearance_mm=L['snap_tool_d']/2-.30,
       pin_overlap_mm3=pinvol,skipped_centering_overlap_mm3=witness,checks=rows)
    dump(report/'非圆挡圈路径.json',info)
    print('12 envelope intersections, no re-centering',witness,flush=True)
if __name__=='__main__':check()
