"""不把中间深度当结果。计算不同相位和游隙下第一组材料相遇的入口边界。"""
from 通用 import *
from j599.gauge import Clearance
import numpy as np
def cap(theta):
    u=np.abs((theta+L['phase_deg']+45.)%90.-45.)
    h=np.maximum(0.,u-L['crest_half_deg'])
    b=L['crown_blend_deg']
    drop=L['slope_mm_per_deg']*np.where(h<=b,h*h/(2*b),h-b/2)
    return S['ring_free_travel']-np.maximum(0.,L['height']-drop)
def main():
    q=Clearance()
    table=[]
    for spacing in (.10,.02):
        theta=np.arange(round(360./spacing))*spacing
        onset=np.array([q.first(v)for v in np.radians(theta)])
        bound=cap(theta)
        for x in (0.,.25,.50,.80,1.05,None):
            setback=bound if x is None else np.full(len(theta),x)
            admissible=setback<=bound+1e-9
            done=onset[admissible]+setback[admissible]
            assert done.min()>6.
            table.append(dict(angular_step_deg=spacing,x='back_contact'if x is None else str(x),tested=len(theta),
                admissible=int(admissible.sum()),earliest_D_mm=done.min(),latest_D_mm=done.max(),
                below_7_85_count=int(np.sum(done<7.85)),at_or_after_7_85=int(np.sum(done>=7.85))))
        if spacing==.10:
            savecsv(report/'初遇牙面角程.csv',[dict(cw_deg=u,nut_depth_first_mm=v,allowable_max_x_mm=z,core_at_rear_contact_mm=v+z)
                    for u,v,z in zip(theta,onset,bound)])
    savecsv(report/'交接几何.csv',table)
    notes=dict(frame='S=D−x。给定相位和起始松量，保持 x 和角度不变沿轴推进，首次碰牙 D*=first(θ)+x。取后止推边界时 x=x_max(θ)。',
        method='有限牙面按共同半径投影求第一相遇。列数是等间隔几何相位统计，未加入寻键误差、摩擦或控制器，更不能解释成装配成功率。',
        positions='6 mm 为途经点。D=7.85 mm 只标记名义交接位置，若更早碰牙应按螺纹接触、螺套松量与控制状态调整。',
        limits='固定 x=1.05 mm 只有处于平地时可用。三个初牙与四组后止推凸轮之间无固定配接键。')
    dump(report/'交接几何.json',notes)
if __name__=='__main__':main()
