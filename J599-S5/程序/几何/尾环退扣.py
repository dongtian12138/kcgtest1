"""尾环退扣刀与锁舌的楔入过程，按真实轴向分段轮廓和最不利截面查间隙。"""
from 通用 import *
import math
def inspect():
    # Tooth and blade share one azimuth. Their radial contact forces are not a spring-life prediction.
    base=L['collar_station'][0]
    bridge=L['collar_tongue_back']
    start,end=L['collar_head_station']
    ri,ro=L['collar_tongue_r']
    catch=L['collar_head_r']
    stroke=L['collar_unlock_radial']
    blade_in,blade_toe,blade_out,bevel=catch-stroke,21.89,21.92,.30
    blade_half_angle=.65
    slots=L['collar_tool_half_deg']
    assert blade_out<21.94 and blade_in>21.49 and blade_half_angle<slots
    assert U['pocket_r']>catch-stroke and ri-stroke>L['snap_r'][1]
    def blade(z,tip):
        if z<tip-1.e-9:return math.inf
        return blade_toe-(blade_toe-blade_in)*min(1.,max(0.,(z-tip)/bevel))
    def gap(tip,forced=None):
        # On each straight interval extrema occur at its endpoints.
        d=max(0.,catch-blade(end,tip)) if forced is None else forced
        candidates=[]
        for z in (base,start,end,bridge,tip,tip+bevel):
            if base-1.e-9<=z<=bridge+1.e-9 and z>=tip-1.e-9:
                moving=ro if z>end+1.e-9 else ro+(catch-ro)*min(1.,max(0.,(z-base)/(start-base)))
                candidates.append(blade(z,tip)-(moving-d))
        return d,min(candidates,default=blade_in-21.49)
    samples=[]
    for motion in ('press','remove'):
        for j in range(253):
            h=j/252 if motion=='press' else 1.-j/252
            tip=24.00-2.52*h
            d,separation=gap(tip)
            assert separation>=-1.e-8 and -1e-8<=d<=stroke+1e-8
            samples.append(dict(action=motion,tip_s_mm=tip,radial_deflection_mm=d,
                blade_to_hook_min_mm=abs(separation) if abs(separation)<1.e-8 else separation,
                shell_bore_margin_at_extraction_mm=U['pocket_r']-catch+d))
    assert abs(max(v['radial_deflection_mm']for v in samples)-stroke)<1.e-8
    bad=gap(21.48,0.)[1]
    assert bad<-.35
    savecsv(report/'尾环退扣行程.csv',samples)
    out=dict(path='四刀同时沿后端槽推进，工具接触斜面向内压舌。压到底后随尾环沿轴向滑动，再逆向抽刀。入位时逆序。',
       blade_radial_range_mm=[blade_in,blade_out],blade_tip_thickness_mm=blade_out-blade_toe,
       blade_side_clearance_mm=math.radians(slots-blade_half_angle)*blade_in,blade_bevel_axial_length_mm=bevel,
       angular_span_deg=2.*blade_half_angle,strokes=len(samples),retracted_bore_clearance_mm=U['pocket_r']-(catch-stroke),
       minimum_radial_clearance_to_retainer_mm=ri-stroke-L['snap_r'][1],
       no_deflection_gap_mm=bad,qualification='后装工装几何假设。前端约 30 微米的刃口及约 20 微米的单边余量对加工和定位敏感。未作工具强度和装配扭力认证。')
    dump(report/'尾环退扣.json',out)
if __name__=='__main__':inspect()
