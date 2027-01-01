"""开口环扩张的两种截面模型。积分得到非均匀变形，用真实挡圈宽度、开口端及工具孔中心位置。
此处不计算切口、冲压残余应力或多轴接触，输出用作安装几何和名义应力审查。
"""
from 通用 import *
import math,numpy as np
from scipy.optimize import minimize_scalar,brentq
from scipy.integrate import cumulative_trapezoid
pi=math.pi
R=sum(L['snap_r'])/2.
t=L['snap_r'][1]-L['snap_r'][0]
z=L['snap_station'][1]-L['snap_station'][0]
E=193000.
EI=E*z*t**3/12.
phi0=math.radians(L['snap_gap_deg']/2)
hole=math.radians(L['snap_hole_angle_deg'])
def section(force,n=1200):
    # Integrate one half starting at the back, where the tangent is known by mirror symmetry.
    a=np.r_[np.linspace(pi,hole,n+1),np.linspace(hole,phi0,41)[1:]]
    theta0=a+pi/2
    integral=lambda f:cumulative_trapezoid(f,R*a,initial=0.)
    x=R*np.cos(a)
    for it in range(40):
        moment=force*np.where(a>=hole,x[n]-x,0.)
        theta=theta0-integral(moment/EI)
        xn=-R+integral(np.cos(theta))
        if np.max(abs(xn-x))<1.e-10:break
        x=xn
    else:raise ArithmeticError('开口环曲率迭代未收敛')
    y=integral(np.sin(theta))
    inner=np.vstack((x-.5*t*np.sin(theta),y+.5*t*np.cos(theta)))
    outer=np.vstack((x+.5*t*np.sin(theta),y-.5*t*np.cos(theta)))
    rmin=lambda c:np.min(np.hypot(inner[0]-c,inner[1]))
    mid=minimize_scalar(lambda v:-rmin(v),bounds=(-3.,3.),method='bounded',options={'xatol':1.e-10})
    cx=float(mid.x)
    midradius=np.hypot(x-cx,y)
    Id=np.hypot(inner[0]-cx,inner[1])
    Od=np.hypot(outer[0]-cx,outer[1])
    d=dict(force_per_tip_N=force,center_x_mm=cx,tool_hole_spacing_mm=2*y[n],
        tool_hole_radius_position_mm=midradius[n],min_inner_mm=Id.min(),max_outer_mm=Od.max(),
        min_without_recenter_mm=rmin(0.),max_local_bending_MPa=moment.max()*t*.5*E/EI,
        mean_bearing_at_tool_hole_MPa=force/(z*L['snap_tool_d']),iterations=it+1)
    return d,(a,x-cx,y,theta,Id,Od,moment)
def evaluate():
    rows=[]
    for d in (.34,.37,.39,.42,.45,.50,.55,.60):
        target=L['snap_r'][0]+d
        F=brentq(lambda P:section(P)[0]['min_inner_mm']-target,.00001,8.)
        q,fields=section(F)
        uniform=E*.5*t*(1./R-1./(R+d))
        rows.append(dict(expansion_mm=d,hub_radial_clearance_mm=q['min_inner_mm']-L['hub_radius'],skirt_clearance_mm=U['pocket_r']-q['max_outer_mm'],
            uniform_curvature_bending_MPa=uniform,**q))
        if abs(d-L['snap_open_radial'])<1.e-7:
            base=rows[-1]
            a,x,y,theta,ri,ro,m=fields
            savecsv(mechanics/'挡圈开口曲线.csv',[dict(initial_azimuth_deg=math.degrees(tt),neutral_x_mm=u,neutral_y_mm=v,
                tangent_angle_deg=math.degrees(w),inside_radius_mm=r0,outside_radius_mm=r1,internal_moment_Nmm=T)
                for tt,u,v,w,r0,r1,T in zip(a,x,y,theta,ri,ro,m)])
            print('nominal',base)
            test,_=section(F,n=4800)
            convergence={k:abs(test[k]-q[k])for k in ('min_inner_mm','max_outer_mm','max_local_bending_MPa')}
    savecsv(mechanics/'挡圈张开敏感性.csv',rows)
    stress=[]
    for record in rows:
        for coefficient in (1.,1.5,2.,3.,4.):
            sig=coefficient*record['max_local_bending_MPa']
            stress.append(dict(expansion_mm=record['expansion_mm'],stress_multiplier=coefficient,
                            nominal_stress_MPa=sig,ratio_annealed_ref=sig/310.,ratio_full_hard_ref=sig/965.))
    savecsv(mechanics/'挡圈局部放大情景.csv',stress)
    dump(mechanics/'挡圈装拆复核.json',dict(assumption='圆弧纯弯曲与钳孔两点加载两种估计。钳孔模型积分变形后的力臂，不把卡环维持正圆。装入前可让环相对轴线横移重新定心。',
        source='https://www.elgiloy.com/wp-content/uploads/2024/06/301-Alloy-Stainless-Steel-Data-Sheet-06042024.pdf',
        E_MPa=E,reference_yield_strengths_MPa=[310,965],nominal=base,refinement_1200_to_4800_abs=convergence,
        caveat='实际牌号、孔边局部应力、张钳定位工具、成形残余应力未知。倍率行是情景，不是预测应力集中系数或许用值。'))
    assert base['hub_radial_clearance_mm']>.09 and base['skirt_clearance_mm']>0.
if __name__=='__main__':evaluate()
