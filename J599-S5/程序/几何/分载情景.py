"""后止推四路独立弹性支承的静态情景。只计算附加闭合量和局部分载，不改动力学参数或力表。"""
from 通用 import *
from 局部承压 import pressure,ri,b,s
from math import radians,sqrt,atan
def solve(F,K,offset):
    # x is additional closure measured from first touch. Each element is unilateral.
    ki=K/len(offset)
    x=0.
    for n in range(1,len(offset)+1):
        x=(F/ki+sum(offset[:n]))/n
        if n==len(offset)or x<=offset[n]:break
    forces=[max(0.,x-y)*ki for y in offset]
    assert abs(sum(forces)-F)<1.e-8
    return x,forces
def main():
    result=[]
    for F in (25.,100.,150.):
        for K in (1000.,2000.,5000.,10000.,20000.,50000.):
            for span in (0.,.005,.015,.030):
                for mode in ('single_early','even_steps'):
                    gaps=[0.,span,span,span]if mode=='single_early'else [0.,span/3.,2.*span/3.,span]
                    x,forces=solve(F,K,gaps)
                    p=pressure(max(forces),1,ri,b,ri*ri*radians(L['face_blend_deg'])/(2*s))
                    overhead=L['rear_stop_range'][0]-L['height']-U['pocket_face']-S['ring_free_travel']
                    result.append(dict(load_N=F,total_stiffness_N_mm=K,gap_spread_mm=span,pattern=mode,
                        closure_after_touch_mm=x,equivalent_lead_deg=x*360./spec['thread']['lead'],
                        active_pairs=sum(v>1.e-7 for v in forces),first_track_N=forces[0],second_track_N=forces[1],
                        third_track_N=forces[2],fourth_track_N=forces[3],largest_share=max(forces)/F,
                        conservative_peak_pressure_MPa=p['p0_MPa'],smooth_plane_residual_gap_mm=overhead-x,
                        outside_one_contact_model=x>=overhead))
    savecsv(mechanics/'静态分载情景.csv',result)
    dump(mechanics/'静态分载说明.json',dict(model='四个独立单向线性支承，单个刚度是表列合计刚度的 1/4。给定轴向力后求附加闭合量。弹性支承只在后止推面闭合后受力。',
      motivation='给定高度误差时，比较缓和局部偏载和保留轴向余量之间的取舍。所有阶差均为假设，未测量样件。',
      offsets={'single_early':'一个先接，其余三个等量滞后','even_steps':'四个面等差错开'},
      limit='当附加闭合量超过光面余隙，需加入其他接触。除非进入多点承力，超限行不能用于预测实际载荷。等效导程角只作量纲对照。独立支承可能需要另设弹性结构，主台架未引入此支路。'))
if __name__=='__main__':main()
