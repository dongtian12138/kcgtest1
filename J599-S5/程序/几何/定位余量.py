"""装配定位偏差情景。分开检查同轴径向余量、周向定位、尾端解锁窗口。
计算对象是机内零件，不能把结果用于插头与插座五键的操作阈值。
"""
from 通用 import *
from math import radians,degrees,sin,cos,sqrt,asin,atan2,hypot
def budget():
    hub=L['hub_radius']
    a=.5*L['key_width']
    half=.5*L['keyway_width']
    x_in=L['key_inner']
    f=L['keyway_floor']
    r=L['rear_stop_r'][0]
    # During the entire translation only the portions inside the shaft cylinder can collide.
    outer_x=sqrt(hub*hub-a*a)
    rows=[]
    for angle in [0.,.01,.02,.03,.04,.05,.06,.07,.10,.20]:
        d=radians(angle)
        upper_y=outer_x*sin(d)+a*cos(d)
        inner_x=x_in*cos(d)-a*sin(d)
        rows.append(dict(misalignment_deg=angle,minimum_same_axis_keyway_side_margin_mm=half-upper_y,
            minimum_floor_margin_mm=inner_x-f,axisymmetric_bore_margin_mm=r-hub,
            centered_key_fits=upper_y<=half and inner_x>=f))
    savecsv(report/'静环键角度余量.csv',rows)
    stack=[]
    # The stop key moves through a rectangular chordal slot. Use full key radial
    # extent for an inward eccentricity, a conservative bound at a displaced axis.
    for delta in (0.,.003,.005,.010,.015,.020,.025,.04,.060,.08):
        theta=max(0.,degrees(asin((half-delta)/r)-asin(a/r)))
        stack.append(dict(absolute_transverse_offset_mm=delta,side_margin_at_zero_yaw_mm=half-a-delta,
            guaranteed_centered_yaw_half_deg=theta if delta<=half-a else None,
            bore_margin_under_same_eccentricity_mm=r-hub-delta))
    savecsv(report/'静环键侧移余量.csv',stack)
    d=read(report/'装拆路径与干涉.json')['elasticity']
    allowance=d['pocket_side_clearance_deg']-d['extra_angle_while_above_bore_deg']
    maxguide=.1
    result=dict(nominal_keyway_rotation_limit_deg=degrees(asin(half/hub)-asin(a/hub)),
         nominal_rear_stop_axial_float_mm=L['key_station'][0]-L['keyway_start'],
         release_angular_space_deg=d['pocket_side_clearance_deg'],cam_tip_motion_deg=d['extra_angle_while_above_bore_deg'],
         residual_release_deg=allowance,black_collar_guide_half_play_deg=maxguide,
         guide_end_can_restrict_release=allowance<maxguide,
         note='同轴几何成立时的尺寸预算。开口环需重新定心，尾圈拆卸先对正导键。假定弹臂中线不伸长，导键偏到一侧时释放余量可能不足。转角与侧移为计算工况，未指定工艺公差。')
    dump(report/'定位余量.json',result)
    print(result)
if __name__=='__main__':budget()
