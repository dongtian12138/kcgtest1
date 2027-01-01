"""单前光肩、后止推环、开口挡圈、可释放尾环与同斜率双平顶过渡承压面。
内部轮廓是工程假设。不得直接用作加工图。
"""
from 实体库 import *

def body26():
    front,end_shoulder=S['collar_z']
    fr,hub=S['collar_r']
    end=S['plug_length']-S['rear_land']-S['rear_thread_length']
    r=S['Rguide']
    band=S['band_range']
    bnd=S['band_recess']
    lead,lip,ra,rb=(bnd[k] for k in ('wall_start_s','outer_land_end_s','inside_r','outside_r'))
    assert lead<lip and S['key_rear']<lip<band[0] and ra<rb<r-.12
    groove=L['stop_groove_radius']
    a,b=L['stop_groove']
    contour=[(17.107,0),(r,0),(r,lip),(rb,lip),(rb,lead),(ra,lead),(ra,band[1]+.02),
        (17.4117,band[1]+.02),(17.4117,14.78),(17.6657,front),(fr,front),(fr,end_shoulder),
        (hub,end_shoulder),(hub,a),(groove,a),(groove,b),(hub,b),(hub,end-.27),(18.67,end),
        (15.94,end),(15.94,front),(S['Rinside'],front),(S['Rinside'],2.03+17.107-S['Rinside']),(17.107,2.03)]
    tube=prof(contour)
    keys=[keyed(r-.12,S['Roverkey'],w,S['key_front'],S['key_rear'],90+ang)
          for w,ang in zip(S['key_widths'],S['N_angles_deg'])]
    ways=[keyed(L['keyway_floor'],hub+.1,L['keyway_width'],L['keyway_start'],end+.1,ang)
          for ang in L['key_angles_deg']]
    return tube.fuse(*keys).cut(*ways).clean()
def housing():
    a=export('P26_housing',body26(),'plug','aluminum','#c6c1b5')
    b=load('P26_rear')
    joined=checked(a.fuse(b,tol=2e-7))
    dest=cad/'P26_one_piece.step'
    cq.exporters.export(joined,str(dest))
    out=checked(loadp(dest))
    err=props(out)['volume_mm3']/(props(a)['volume_mm3']+props(b)['volume_mm3'])-1
    assert abs(err)<1e-6
    print('P26_one_piece',err,flush=True)
    dump(report/'P26_one_piece.json',dict(solids=1,valid=True,rel_error=err,sha256=sha(dest)))

R=L['radius']
H=L['height']
k=L['slope_mm_per_deg']
free=S['ring_free_travel']
W=L['linear_equivalent_half_width_deg']
top=L['land_width_mm']
lam=L['face_blend_deg']
def a_deg(top=top):
    return degrees(top/(2*R))
def loss(offset,Lam=lam,top=top):
    z=np.maximum(0.,np.abs(offset)-a_deg(top))
    if Lam==0.:return k*z
    return k*np.where(z<=Lam,z*z/(2.*Lam),z-.5*Lam)
def limit(u,Lam=lam,top=top):
    # Identical convex drops, so the sum reaches its minimum midway between the summit lines.
    v=(np.asarray(u)+45.)%90.-45.
    return free-np.maximum(0.,H-2.*loss(v*.5,Lam,top))
def profile(follower,Lam=lam,top=top):
    a=a_deg(top)
    if follower:
        ri,ro=L['follower_ri'],L['follower_ro']
        z=L['follower_tip']; zbase=U['pocket_face']
        sign=-1.
    else:
        ri,ro=L['face_ri'],L['face_ro']
        zbase=L['rear_stop_range'][0]
        z=zbase-H
        sign=1.
    end=a+abs(zbase-z)/k+.5*Lam
    bottom=zbase+.04*sign
    def patch(start,finish):
        wires=[]
        for ph in np.linspace(start,finish,9):
            th=radians(ph)
            val=z+sign*float(loss(ph,Lam,top))
            points=[V(r*cos(th),r*sin(th),s)for r,s in
                ((ri,val),(ro,val),(ro,bottom),(ri,bottom))]
            wires.append(cq.Wire.makePolygon(points,close=True))
        return checked(cq.Solid.makeLoft(wires,False))
    # Use a true planar land, integrated with the adjoining angular ramps.
    pad=ann(ri,ro,min(z,bottom),max(z,bottom),-a,a)
    components=[]
    for s in (-1.,1.):
        if Lam>0.:components.append(patch(*sorted((s*a,s*(a+Lam)))))
        components.append(patch(*sorted((s*(a+Lam),s*end))))
    return checked(pad.fuse(*components).clean())
def stop(Lam=lam,top=top):
    a,b=L['rear_stop_r']
    lo,hi=L['rear_stop_range']
    base=ann(a,b,lo,hi)
    keys=[keyed(L['key_inner'],a+.08,L['key_width'],*L['key_station'],q) for q in L['key_angles_deg']]
    unit=profile(False,Lam,top)
    lobes=[rotation(unit,L['phase_deg']+i*L['period_deg']) for i in range(L['count'])]
    return checked(base.fuse(*keys,*lobes).clean())
def snap(expansion=0.):
    # Inextensible centre line. Width remains constant during expansion.
    a,b=L['snap_r']
    lo,hi=L['snap_station']
    rn=.5*(a+b)
    ratio=rn/(rn+expansion)
    half=180.-(180.-L['snap_gap_deg']/2)*ratio
    h=half+(L['snap_hole_angle_deg']-L['snap_gap_deg']/2)*ratio
    d=cyl(.5*L['snap_tool_d'],lo-.01,hi+.01).translate((rn+expansion,0,0))
    return ann(a+expansion,b+expansion,lo,hi,half,360-half).cut(rotation(d,h),rotation(d,-h)).clean()
def sleeve():
    # The front barrel, knurl and real internal thread retain the revision 4 dimensions.
    nose=S['ring_front'];rear=S['ring_end'];r=S['ring_out'];rn=U['nose_radius'];rb=U['back_radius']
    lo,hi=S['nut_inner_flange'];R=S['ring_relief_radius'];rh=S['nut_lip_r']
    z=U['pocket_face'];rr=U['pocket_r'];zrad=U['step_inner_r']
    dd=pair()[1]
    outline=[(21.0693,nose),(rn-.06,nose),(rn,nose+.06),(rn,S['ring_step']),
        (r,U['chamfer_end']),(r,U['ridge_end']),(rb,U['chamfer_back']),
        (rb,rear-.18),(rb-.18,rear),(rr+.15,rear),(rr,rear-.15),
        (rr,z),(zrad,z),(zrad,hi),(rh,hi),(rh,lo),(R,lo),(R,14.96),(dd.major,14.96),(dd.major,6.365),(21.0693,6.365)]
    blank=prof(outline)
    f=profile(True)
    blank=blank.fuse(*[rotation(f,i*L['period_deg']) for i in range(L['count'])])
    pockets=[]
    for ang in L['collar_lugs_deg']:
        d=U['pocket_key_width_deg']/2
        a=L['collar_tool_half_deg']
        pockets.append(ann(rr-.03,U['pocket_key_r'],21.12,21.83,ang-d,ang+d))
        pockets.append(ann(rr-.03,21.94,21.81,rear+.02,ang-a,ang+a))
    for ang in L['collar_guide_deg']:
        d=L['collar_guide_half_deg']+.10
        pockets.append(ann(rr-.03,21.89,21.19,rear+.02,ang-d,ang+d))
    blank=blank.cut(*pockets).clean()
    checked(blank)
    print('止推随动点与槽',len(blank.Faces()),flush=True)
    # Round-ended axial scallops. A radial end mill produces the observed U outline.
    w=U['flat_width']/2;e=U['flat_end']-w;u0=U['flat_bottom']
    cutter=(cq.Workplane('YZ',origin=(u0,0,0)).moveTo(-w,5.67).lineTo(w,5.67).lineTo(w,e)
            .threePointArc((0,e+w),(-w,e)).close().extrude(2.60).val())
    phase=U['slot_phase_deg'];ng=U['sectors']
    blank=blank.cut(*[rotation(cutter,phase+j*360./ng)for j in range(ng)])
    # Straight V cuts with a narrow flat land between cuts, terminating on both bevels.
    depth=U['flute_depth'];angle=U['flute_opening_deg']*pi/360.
    rootrad=r-depth;span=r*math.sin(angle)*(r+.3-rootrad)/(r*math.cos(angle)-rootrad)
    groove=(cq.Workplane('XY',origin=(0,0,6.12)).polyline([(rootrad,0),(r+.3,span),(r+.3,-span)]).close().extrude(10.35).val())
    m=U['n_per_sector'];flutes=[]
    for i in range(ng):
        for j in range(m):
            a=phase+(i+.5)*360/ng+(j-.5*(m-1))*U['flute_pitch_deg']
            flutes.append(rotation(groove,a))
    print('cut',len(flutes),'flutes',flush=True)
    blank=blank.cut(*flutes)
    print('sleeve',blank.isValid(),len(blank.Solids()),len(blank.Faces()),flush=True)
    tooth=tooth_build(dd,.035)
    return checked(blank.fuse(*[rotation(tooth,j*120.)for j in range(3)],tol=5.e-7)).Solids()[0]
def collar():
    a,b,c=L['collar_station']
    ri,ro,cap=L['collar_r']
    ring=prof([(ri,a),(ro,a),(ro,b),(cap,b),(cap,c-.08),(cap-.08,c),(ri+.06,c),(ri,c-.06)])
    cuts=[]
    for ang in L['collar_lugs_deg']:
        u,v=L['collar_window_deg']
        h=L['collar_tool_half_deg']
        cuts.append(ann(ri-.02,ro+.10,a-.02,22.06,ang+u,ang+v))
        cuts.append(ann(21.49,cap+.04,22.02,c+.04,ang-h,ang+h))
    ring=ring.cut(*cuts).clean()
    tabs=[]
    for ang in L['collar_guide_deg']:
        d=L['collar_guide_half_deg']
        tabs.append(ann(ro-.05,L['collar_guide_r'],21.23,22.16,ang-d,ang+d))
    for ang in L['collar_lugs_deg']:
        tabs.append(rotation(tongue(),ang))
    return ring.fuse(*tabs).clean()
def tongue():
    r0,r1=L['collar_tongue_r']
    z0=L['collar_station'][0]
    z1=L['collar_tongue_back']
    d=L['collar_head_span_deg']/2
    a,b=L['collar_head_station']
    rt=L['collar_head_r']
    arm=ann(r0,r1,z0,z1,L['collar_window_deg'][0]-.2,d)
    catch=rotation(prof([(r1-.04,z0),(r1,z0),(rt,a),(rt,b),(r1-.04,b)],2*d),-d)
    return arm.fuse(catch).clean()
if __name__=='__main__':
    for key,func in dict(shell=housing,stop=lambda:export('P26_rear_stop',stop(),'plug',L['stop_material'],'#788187'),
      snap=lambda:export('P26_snap_ring',snap(),'plug','steel','#89949a'),
      cap=lambda:export('P26_rear_collar',collar(),'ring','polymer','#23292a'),
      nut=lambda:export('P26_coupling_ring',sleeve(),'ring','aluminum','#c8c3b8')).items():
        if len(sys.argv)==1 or key in sys.argv[1:]:func()
