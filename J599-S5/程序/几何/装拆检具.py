"""第五版后限位总成实体检具。
先以包容整个路径的实体做连续排除，再在装拆关键帧直接做布尔交叠。
挡圈采用中性线等弧长模型，舌片退扣用几何包络。二者均需实物应力和寿命另验。
"""
from 锁止总成 import *
def pathguard():
    f,h=S['collar_r']
    lip=S['nut_lip_r'];minor=spec['thread']['internal_radius'][0]
    stop_i,stop_o=L['rear_stop_r']
    a,b=L['rear_stop_range']
    ci,co,ce=L['collar_r']
    sa,sb=L['snap_r']
    g1,g2=L['stop_groove']
    c0,c1,c2=L['collar_station']
    k0,k1=L['key_station']
    tip=L['follower_tip']
    arm=L['collar_tongue_r']
    gap=L['collar_unlock_radial']
    q=U['pocket_r']
    free=S['ring_free_travel']
    crest=a-L['height']
    rows=[]
    def gaptest(name,value,minimum=0.,exact=False):
        assert value>=minimum-1e-9 and (exact or value>1.e-7),(name,value,minimum)
        rows.append(dict(name=name,value_mm=value,reference_min_mm=minimum,closure_allowed=exact))
    gaptest('1 内牙越前挡肩',minor-f)
    gaptest('2 光肩承压宽',f-lip,.5)
    gaptest('3 内唇越后轴颈及附件牙顶',lip-max(h,S['Rrear']),.14)
    gaptest('4a 静止止推环与螺套后腔径向',q-stop_o)
    gaptest('4b 静止止推环内孔与轴颈径向',stop_i-h)
    gaptest('5a 黑尾环与挡圈及附件牙顶径向',ci-max(sb,S['Rrear']))
    gaptest('5b 尾环导入圆柱与腔壁径向',q-co)
    gaptest('6 黑尾环与静止环轴向',c0-b)
    gaptest('7 前唇背面与凸轮峰顶',crest-(S['nut_inner_flange'][1]+free))
    gaptest('满游隙时后腔底面与最高凸轮',crest-U['pocket_face']-free)
    gaptest('1.08 mm 对照时后腔底面余量',crest-U['pocket_face']-1.08)
    gaptest('随动根部圆角内侧支承宽',L['follower_ri']-U['step_inner_r'])
    gaptest('平面总游隙',a-tip)
    gaptest('峰顶总游隙',crest-tip)
    gaptest('通槽对键单边宽度',.5*(L['keyway_width']-L['key_width']))
    gaptest('键顶与槽底径向',L['key_inner']-L['keyway_floor'])
    gaptest('键顶越附件牙顶',L['key_inner']-S['Rrear'])
    gaptest('槽底与壳内孔最薄径厚',min(L['stop_groove_radius'],L['keyway_floor'])-15.94)
    gaptest('键前端至定位槽封闭端面',k0-L['keyway_start'])
    gaptest('键后端至挡圈槽',g1-k1)
    gaptest('挡圈内缘嵌入轴颈',h-sa)
    gaptest('挡圈外缘覆盖止推环',sb-stop_i)
    gaptest('挡圈内缘至卡槽底',sa-L['stop_groove_radius'])
    gaptest('挡圈张开后越轴颈',sa+L['snap_open_radial']-h)
    gaptest('挡圈张开后越螺套后裙',q-sb-L['snap_open_radial'])
    gaptest('挡圈安装时槽宽余量',g2-g1-(L['snap_station'][1]-L['snap_station'][0]))
    gaptest('挡圈受载位与槽后壁闭合',g2-L['snap_station'][1],exact=True)
    gaptest('卡舌压下后过内腔',q-(L['collar_head_r']-gap))
    gaptest('卡舌受压内侧至挡圈',arm[0]-gap-sb)
    gaptest('卡舌径向锁入量',L['collar_head_r']-q)
    gaptest('卡舌背面至止退盲槽余量',21.83-L['collar_head_station'][1])
    gaptest('导键单侧周向余量',radians(.10)*co)
    gaptest('退扣工装槽外侧径向余量',21.94-21.92)
    gaptest('后开让位槽外沿至五键',S['band_recess']['outer_land_end_s']-S['key_rear'])
    savecsv(report/'装拆尺寸链.csv',rows)
    return rows
def strain():
    a,b=L['snap_r']
    r=(a+b)*.5
    d=L['snap_open_radial']
    half=(b-a)*.5
    ratio=r/(r+d)
    angle=360.-(360.-L['snap_gap_deg'])*ratio
    kinematic=half*(1./r-1./(r+d))
    # Clamped-root polynomial displacement envelope 3t²−2t³.
    length=radians(abs(L['collar_window_deg'][0])-L['collar_head_span_deg']/2)*sum(L['collar_tongue_r'])/2
    t=L['collar_tongue_r'][1]-L['collar_tongue_r'][0]
    h=L['collar_unlock_radial']
    deflection=3*t*h/length**2
    # Angular widening bound from inextensible neutral arc, valid at intermediate deflections.
    R=sum(L['collar_tongue_r'])/2
    xx=np.linspace(0.,1.,2001)
    rr=R-h*(3*xx**2-2*xx**3)
    dr=-6*h*xx*(1-xx)/length
    ds=np.diff(xx)*length
    dtheta=np.sqrt(1.-dr**2)/rr
    shift=degrees(np.sum(.5*(dtheta[:-1]+dtheta[1:])*ds)-length/R)+L['collar_head_span_deg']*h/(R-h)
    spare=.5*(U['pocket_key_width_deg']-L['collar_head_span_deg'])
    # Fully retracted head passes *below* the bore, so azimuth then only needs to clear the window.
    room=L['collar_window_deg'][1]-L['collar_head_span_deg']/2
    assert room>shift
    swept=[]
    for displacement in np.linspace(0.,h,361):
        Rr=R-displacement*(3*xx**2-2*xx**3)
        dd=-6*displacement*xx*(1-xx)/length
        th=np.sqrt(1-dd*dd)/Rr
        delta=degrees(np.sum(.5*(th[:-1]+th[1:])*ds)-length/R)+L['collar_head_span_deg']*displacement/(R-displacement)
        swept.append((displacement,delta,L['collar_head_r']-displacement))
    side=max(u for x,u,radius in swept if radius>U['pocket_r'])
    assert side<spare,(side,spare)
    return dict(snap_neutral_radius_mm=r,snap_opening_change_mm=d,snap_expanded_gap_deg=angle,
        nominal_change_in_snap_outer_fibre_strain=kinematic,arm_effective_length_mm=length,
        arm_thickness_mm=t,arm_radial_deflection_mm=h,arm_bending_strain_estimate=deflection,
        inextensible_arm_head_extra_angle_deg=shift,extra_angle_while_above_bore_deg=side,
        pocket_side_clearance_deg=spare,unloaded_window_clearance_deg=room,
        limit='挡圈按中性层弧长不变。卡舌按两端切向连续曲线估算，未包含根部应力集中、倒角和温变。仅用于几何可达性，不能据此报材料强度或循环寿命。')
class Bench:
    def __init__(self):
        self.H=load('P26_housing')
        self.T=load('P26_rear')
        self.N=load('P26_coupling_ring')
        self.A=load('P26_rear_stop')
        self.B=load('P26_snap_ring')
        self.C=load('P26_rear_collar')
        self.rows=[]
    def test(self,tag,a,b,positive=False,move='assembly',**pose):
        v=common(a,b)
        match=v>1.e-4 if positive else v<1.e-6
        row=dict(feature=tag,motion=move,pose=pose,expected_interference=positive,overlap_mm3=v,passed=match)
        self.rows.append(row)
        print(tag,move,pose,round(v,9),match,flush=True)
        if not match:raise ArithmeticError(row)
    def path(self):
        t=self.test
        H,T,N,A,B,C=self.H,self.T,self.N,self.A,self.B,self.C
        # P26_one_piece is the union of H and T. H contacts T only at their coincident end faces.
        # Bound the entire motion of the core in the nut frame by a non-revolving envelope.
        front,hub=S['collar_r']
        wall=S['collar_z'][1]
        sweep=prof([(15.5,-33.),(front,-33.),(front,wall),(hub,wall),(hub,32.),(15.5,32.)])
        t('01 螺套沿轴向装入及反向抽出全路程',N,sweep,move='swept_envelope',x_min=0.,x_max=31.10)
        # Finite upper bound for every revolution of the fixed keyed stop during insertion.
        lo,hi=L['rear_stop_range']
        s1=ann(*L['rear_stop_r'],lo-L['height']-.02,33.)
        key=[keyed(L['key_inner'],L['rear_stop_r'][0]+.08,L['key_width'],L['key_station'][0]-.02,33.,ang)
             for ang in L['key_angles_deg']]
        s1=s1.fuse(*key)
        for name,other in [('主壳',H),('尾牙',T),('螺套',N)]:
            t('02 止推环含止转键越'+name,s1,other,move='swept_envelope')
        # Keep the stop 15 µm forward. The circlip is centred 7.5 µm ahead of its loaded position.
        d=.015
        f=.0075
        a,b=L['snap_r']
        extra=L['snap_open_radial']
        lo,hi=L['snap_station']
        out=ann(a+extra,b+extra,lo-f,34.)
        retract=ann(a,b+extra,lo-f,hi-f)
        for name,other in [('主壳',H),('尾牙',T),('止推环',axial(A,-d)),('螺套',N)]:
            t('03 张圈沿轴向越'+name,out,other,move='swept_envelope')
            t('04 挡圈径向回缩及反向扩张对'+name,retract,other,move='swept_envelope')
        # Tool tips follow centre-line holes. Their shanks stay in this radial annulus.
        pliers=ann(.5*(a+b)-.30,.5*(a+b)+extra+.30,lo+.05,33.)
        for name,other in [('主壳',H),('尾牙',T),('螺套',N),('止推环',axial(A,-d))]:
            t('05 挡圈钳通道对'+name,pliers,other,move='swept_envelope')
        c0,c1,c2=L['collar_station']
        ci,co,ce=L['collar_r']
        # After radial tool insertion the tongue and head fit inside the cylindrical insertion envelope.
        rim=prof([(ci,c0),(co,c0),(co,c1),(ce,c1),(ce,33.),(ci,33.)])
        half=L['collar_guide_half_deg']
        keys=[ann(co-.01,L['collar_guide_r'],21.23,33.,ang-half,ang+half)for ang in L['collar_guide_deg']]
        rim=rim.fuse(*keys)
        for name,other in [('主壳',H),('尾牙',T),('螺套',N),('挡圈',B),('止推环',A)]:
            t('06 尾环退舌含导键越'+name,rim,other,move='swept_envelope')
        # 2.2° pocket covers the small outward angular displacement predicted by the inextensible beam estimate.
        for k,ang in enumerate(L['collar_lugs_deg']):
            hh=.5*L['collar_head_span_deg']
            path=ann(L['collar_tongue_r'][0]-L['collar_unlock_radial'],L['collar_head_r'],
                c0,L['collar_head_station'][1],ang-hh,ang+hh+.199)
            t('07 卡舌径向锁入与释放',path,N,move='swept_envelope',tab=k)
            tool=ann(21.51,21.92,21.48,33.,ang-.65,ang+.65)
            t('08 四爪退扣刀对螺套',tool,N,move='swept_envelope',tab=k)
            t('08 退扣刀通过尾环背面',ann(21.51,21.92,21.90,33.,ang-.65,ang+.65),C,move='swept_envelope',tab=k)
        # Direct forward and reverse insertion samples. Reversal traverses exactly the same solid spaces.
        for x in (31.1,22.65,15.5,8.4,.80,0.):
            t('螺套装入关键帧',axial(N,x),H,move='-s',x_mm=x)
        for x in (12.0,2.2,.52,0.,-.015):
            t('止推环装入关键帧',axial(A,x),H,move='-s',x_mm=x)
        for x in (0.,.9,9.9):
            t('张圈就位',axial(snap(extra),x-f),H,move='-s',x_mm=x-f)
        for d0 in np.linspace(extra,0.,5):
            ring=axial(snap(d0),-f)
            t('张圈落槽',ring,H,move='radial',expansion_mm=d0)
        for d0 in np.linspace(0.,extra,5):
            ring=axial(snap(d0),-f)
            t('拆卸张圈',ring,H,move='radial',expansion_mm=d0)
        for x in (0.,1.82,10.3):
            t('张圈取出',axial(snap(extra),x-f),H,move='+s',x_mm=x-f)
        for x in (-.015,.00,.62,2.55,12.):
            t('止推环拆出关键帧',axial(A,x),H,move='+s',x_mm=x)
        for x in (0.,.52,7.6,15.,23.,31.1):
            t('螺套拆出关键帧',axial(N,x),H,move='+s',x_mm=x)
    def poses(self):
        H,T,N,A,B,C=self.H,self.T,self.N,self.A,self.B,self.C
        t=self.test
        for tag,q,u in [('静环和主壳',A,H),('挡圈和主壳',B,H),('静环和挡圈',A,B),('尾环和螺套',C,N),
                        ('静环与尾牙',A,T),('挡圈与尾牙',B,T)]:
            t(tag,q,u)
        for theta in (0.,22.5,45.,67.5):
            for x in (0.,.5,S['ring_free_travel']):
                n=axial(rotation(N,-theta),x);c=axial(rotation(C,-theta),x)
                for tag,q,u in [('螺套与主壳',n,H),('螺套与静环',n,A),('螺套与挡圈',n,B),
                                ('尾环与主壳',c,H),('尾环与静环',c,A),('尾环与挡圈',c,B)]:
                    t(tag,q,u,move='stroke',cw_deg=theta,x_mm=x)
        sat=S['ring_free_travel']
        peak=rotation(N,L['phase_deg'])
        for tag,q,u in [
            ('前肩压入 0.020',axial(N,-.020),H),
            ('后平地压入 0.020',axial(N,sat+.020),A),
            ('峰顶压入 0.020',axial(peak,sat-L['height']+.020),A),
            ('峰顶错误地强给满游隙',axial(peak,sat),A),
            ('止转键错 8°',rotation(A,8.),H),
            ('挡圈未张开跨过轴颈',axial(B,.66),H),
            ('挡圈未取出就拔静环',axial(A,.020),B),
            ('尾环未退舌强拔',axial(C,.14),N),
            ('尾环导键错 10°',rotation(C,10.),N),
            ('挡圈留在槽内先拔螺套',axial(N,2.74),B)]:
            t(tag,q,u,True,move='positive')
    def run(self):
        chain=pathguard()
        limits=strain()
        self.path()
        self.poses()
        flags=[r['overlap_mm3']for r in self.rows if r['expected_interference']]
        good=[r['overlap_mm3']for r in self.rows if not r['expected_interference']]
        meta={k:sha(components/(k+'.step'))for k in ['P26_housing','P26_rear','P26_rear_stop','P26_snap_ring',
              'P26_rear_collar','P26_coupling_ring']}
        out=dict(sources=meta,summary=dict(checks=len(self.rows),negative_controls=len(good),positive_controls=len(flags),
           max_allowed_pose_overlap_mm3=max(good),min_positive_overlap_mm3=min(flags),dimensions=len(chain)),
           motions='螺套前移、静止环沿双槽入位并前移 0.015、张圈入槽、退舌装尾环。逆序可拆。外露塑料环由退扣孔解除舌片。几何上包络包含刚体平移和弹性件变形范围。',
           narrowest_at_thrust_lip_mm=S['nut_lip_r']-S['collar_r'][1],
           narrowest_at_passing_internal_crest_mm=spec['thread']['internal_radius'][0]-S['collar_r'][0],
           limit='局部 0.14 mm 要求若扩展为全路径，内牙越前肩为 0.1244 mm。几何按名义同轴检具验证，不是实测间隙或量产公差鉴定。',
           elasticity=limits,checks=self.rows)
        dump(report/'装拆路径与干涉.json',out)
        print(out['summary'],flush=True)
if __name__=='__main__':Bench().run()
