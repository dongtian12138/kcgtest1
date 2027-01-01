"""固定本体、前肩与牙侧起始。首次后贴角的纯几何上限。
只追踪首次闭合，之后必须由真实动力学决定本体是否已移动。
"""
from 通用 import *
from math import radians,sqrt,pi,floor,ceil
from j599.gauge import Clearance
def rollover(query):
    return (query+period*.5)%period-period*.5
def free_x(phase):
    t=max(0.,abs(rollover(phase))-a)
    h=(t*t*.5/transition if t<transition else t-transition*.5)*k
    return free-max(0.,height-h)
gauge=Clearance()
pitch_per_deg=spec['thread']['lead']/360.
beta=gauge.backlash/pitch_per_deg
period=L['period_deg'];a=L['crest_half_deg']
transition=L['crown_blend_deg'];k=L['slope_mm_per_deg']
half=L['half_width_deg'];free=S['ring_free_travel'];height=L['height']
earliest=beta+(free-height)/pitch_per_deg
latest=beta+free/pitch_per_deg
def first(phase):
    p=rollover(phase)
    # Piecewise derivative zeros and breakpoints. A single monotone bisection would miss
    # an intervening contact on the cam that clears again in the hypothetical continuation.
    boundaries={earliest,latest}
    for rev in (-2,-1,0,1,2):
        for dist in (0.,a,a+transition,a+pitch_per_deg*transition/k,half):
            for sign in (-1.,1.):
                v=p+rev*period+sign*dist
                if earliest<v<latest:boundaries.add(v)
    demand=lambda v:free_x(p-v)-(v-beta)*pitch_per_deg
    prior=earliest
    for v in sorted(boundaries):
        if demand(v)<=1.e-12:
            lo,hi=prior,v
            for _ in range(42):
                mid=.5*(lo+hi)
                if demand(mid)>0.:lo=mid
                else:hi=mid
            assert abs(demand(hi))<1.e-10,(p,hi,demand(hi))
            return hi
        prior=v
    raise ArithmeticError(p)
def main():
    cases=[]
    for D in (12.50,S['shoulder']):
        for j in range(3):
            th=L['tight_nominal_deg']+(D-S['shoulder'])/pitch_per_deg+120.*j
            phase=th+L['phase_deg']
            onset=first(phase)
            x=(onset-beta)*pitch_per_deg
            for n in range(121):
                angle=onset*n/120.
                y=pitch_per_deg*max(0.,angle-beta)
                assert gauge.signed(D-y,radians(th-angle))> -1.e-9
                assert y<=free_x(phase-angle)+1.e-9
            cases.append(dict(body_depth_mm=D,start_offset_deg=j*120,initial_cw_deg=th,initial_u_deg=rollover(phase),
                 backlash_deg=beta,first_closure_deg=onset,x_at_closure_mm=x,shortening_from_ideal_flat_deg=latest-onset))
    savecsv(report/'三起扣首次后贴.csv',cases)
    rows=[]
    for n in range(1800):
        phase=n*.05
        att=first(phase)
        rows.append(dict(starting_phase_deg=phase,first_closure_deg=att,x_at_closure_mm=(att-beta)*pitch_per_deg))
    savecsv(report/'换向相位扫描.csv',rows)
    dump(report/'换向首次后贴.json',dict(assumption='前肩 x=0 且旋紧牙侧接触。假定本体轴向不动，旋松先耗牙隙再按导程退移。遇到第一个后止推闭合即停止。',
       scope='纯几何边界，不推断卡顿、摩擦保持或本体运动。每条起扣用有限牙面量规复查起点至首次后贴的 121 个姿态。相位网格只描述几何分布。',
       phases=cases,ideal_flat_deg=latest,geometric_lower_bound_deg=earliest,n_samples=len(rows),
       early_count=sum(q['first_closure_deg']<latest-1.e-6 for q in rows)))
if __name__=='__main__':main()
