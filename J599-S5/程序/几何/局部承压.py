"""局部承压筛查。此脚本只读几何量，不对接触力表作任何修改。"""
from 通用 import *
from math import sqrt,radians,degrees,pi,atan,asin
R=L['radius']
ri=L['follower_ri']; ro=L['follower_ro']
b=ro-ri
s=L['slope_mm_per_rad']
mu=spec.get('mechanics',{}).get('mu_cam',.16)
# Homogeneous bodies. Approximate ratios and elastic properties are scenarios, not coupon measurements.
E1,E2=69000.,193000.
n1,n2=.33,.30
El=1./((1-n1*n1)/E1+(1-n2*n2)/E2)
def pressure(F,active,r,l,rho,climbing=True):
    q=s/r if climbing else 0.
    P=F*sqrt(1.+q*q)/(1.-mu*q)
    w=P/active/l
    h=sqrt(4.*w*rho/(pi*El))
    p=sqrt(w*El/(pi*rho))
    return dict(F_normal_N=P,force_per_mm=w,half_width_um=h*1000.,p0_MPa=p,
        tau_estimate_MPa=.30*p,Tresca_screen_MPa=.60*p,
        ratio_vs_240MPa=.60*p/240.,ratio_vs_503MPa=.60*p/503.)
def linecheck():
    stress=[]
    for F in (25.,100.,150.):
        for n in (4,2,1):
            for labelled,target in [('mean',R),('inner',ri)]:
                for length in (b,b/2.):
                    for blend in (0.,.5,1.,1.25,1.5,1.75,2.,2.25):
                        # 0 denotes the discarded circular 55 µm tip, not a mathematically sharp ridge.
                        rho=.055 if blend==0. else target*target*radians(blend)/(2.*s)
                        row=pressure(F,n,target,length,rho)
                        stress.append(dict(axial_N=F,loaded_tracks=n,radius=labelled,
                            radial_contact_length_mm=length,profile='circular_tip' if blend==0. else 'paired_blend',
                            each_transition_deg=blend,effective_curvature_radius_mm=rho,**row))
    savecsv(mechanics/'端面线接触敏感性.csv',stress)
    nominal=[row for row in stress if row['each_transition_deg']==L['face_blend_deg']and row['radial_contact_length_mm']==b and row['radius']=='inner']
    # Full land and first contact on matching slopes. Areas derate under angular error, runout and edge contact.
    bearing=[]
    for F in (25.,100.,150.):
        for m in (4,2,1):
            q=s/R
            patch=b*L['land_width_mm']
            normal=F*sqrt(1+q*q)/(1.-mu*q)
            ray_span=L['linear_equivalent_half_width_deg']-L['face_blend_deg']
            assert ray_span>0
            slope_patch=R*b*radians(ray_span)*sqrt(1+q*q)
            bearing.append(dict(axial_N=F,loaded_tracks=m,land_area_per_track_mm2=patch,land_mean_MPa=F/m/patch,
                slope_first_span_deg=ray_span,slope_first_area_per_track_mm2=slope_patch,
                slope_first_mean_MPa=normal/m/slope_patch))
    savecsv(mechanics/'平顶与等坡承压.csv',bearing)
    return nominal
def structure():
    hub=L['hub_radius'];key=L['key_width']
    key_effective= sqrt(hub*hub-(key*.5)**2)-L['key_inner']
    axial=L['key_station'][1]-L['key_station'][0]
    key_area=key_effective*axial
    rk=L['key_inner']+key_effective/2
    clip_angle=radians(360.-L['snap_gap_deg'])-4.*asin(.5*L['keyway_width']/L['hub_radius'])
    clip_area=.5*clip_angle*(hub**2-L['snap_r'][0]**2)
    lip=S['nut_lip_r']
    f=S['collar_r'][0]
    face_area=pi*(f*f-lip*lip)
    root=L['stop_groove_radius'];z1=L['stop_groove'][1]
    tail=S['plug_length']-S['rear_land']-S['rear_thread_length']
    # No credit for the 0.27 mm axial end taper.
    shear_area=clip_angle*root*(tail-.27-z1)
    lever_mm=L['snap_r'][1]-L['snap_r'][0]
    z_thick=L['snap_station'][1]-L['snap_station'][0]
    values=[]
    for F in (25.,100.,150.):
        q=s/R
        torque=F*R*(q+mu)/(1.-mu*q)
        for n in (2,1):
            key_F=torque/(n*rk)
            values.append(dict(axial_N=F,static_keys_loaded=n,uphill_moment_Nmm=torque,
                 key_F_N=key_F,key_bearing_area_mm2=key_area,key_pressure_MPa=key_F/key_area,
                 static_key_root_shear_MPa=key_F/(key*axial),groove_back_pressure_MPa=F/clip_area,
                 tail_lip_shear_MPa=F/shear_area,snap_uniform_cantilever_MPa=6.*F*lever_mm/(clip_angle*hub*z_thick**2),
                 plain_front_mean_MPa=F/face_area))
    savecsv(mechanics/'止转键及挡肩载荷.csv',values)
    part=S['band_recess']
    return dict(locating_key_flank_engaged_height_mm=key_effective,locating_key_tangential_slack_one_side_deg=degrees(atan(.5*(L['keyway_width']-key)/rk)),
        locating_key_forward_slack_mm=L['key_station'][0]-L['keyway_start'],
        ring_bearing_side_clearance_deg=.1,ring_retention_axial_slack_mm=21.83-L['collar_head_station'][1],
        keyway_wall_min_mm=L['keyway_floor']-15.94,annular_groove_wall_mm=root-15.94,rear_lip_length_excluding_taper_mm=tail-.27-z1,
        EMI_recess_inside_wall_mm=part['inside_r']-S['Rinside'],
        EMI_recess_outer_wall_mm=S['Rguide']-part['outside_r'],EMI_recess_depth_mm=part['outer_land_end_s']-part['wall_start_s'],
        five_key_underlying_land_mm=part['outer_land_end_s']-S['key_rear'],
        groove_bearing_area_mm2=clip_area,groove_lip_shear_area_mm2=shear_area,front_area_mm2=face_area)
def main():
    d=structure()
    table=linecheck()
    old=[dict(axial_N=F,**pressure(F,4,R,b,.055,False))for F in (25.,100.)]
    info=dict(material_inputs=dict(aluminum_MPa=E1,aluminum_nu=n1,steel_MPa=E2,steel_nu=n2,E_star_MPa=El,
          basis='室温均质半空间。铝、钢与泊松比采用代表值，实际基材及化镀层未检定。'),
        source=dict(line='https://teaching.eng.cam.ac.uk/system/files/3c8_2022_exam_withanswers.pdf#page=7',
          old_tip='0.055 mm 半径圆柱顶，按 4 条各长 1.7 mm 的无摩擦平地接触。',
          aluminum6061='https://www.hydro.com/globalassets/01-products--services/extruded-profiles/americas/ena-resources/alloy-data-sheets/hydro_2019_data_sheet_6061.pdf#page=2',
          aluminum7075='https://online.kaiseraluminum.com/depot/PublicProductInformation/Document/1042/Kaiser_Aluminum_7075_Tube_and_Pipe.pdf#page=1',
          steel301='https://www.elgiloy.com/wp-content/uploads/2024/06/301-Alloy-Stainless-Steel-Data-Sheet-06042024.pdf'),
        screen='内缘处的最小曲率半径与等坡最大法向载荷组合，保守筛查局部趋势，非接触压力上限。净压平面不应用线接触公式。',
        limitation='未解分层镀膜、塑性变形、微观棱边、磨耗或偏心接触。忽略摩擦剪应力后的 Tresca 筛查只用于不同剖面对比，不能认定材料安全。',
        dimensions=d,old_tip_plain=old,nominal_blend_inner=table)
    dump(mechanics/'承压与限位.json',info)
    for p in table:
        print(p['axial_N'],p['loaded_tracks'],p['p0_MPa'],p['Tresca_screen_MPa'])
if __name__=='__main__':main()
