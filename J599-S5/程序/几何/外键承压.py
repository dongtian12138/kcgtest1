"""五键与屏蔽簧退让槽的名义承压预算，采用有效重合投影，并扣掉悬伸段。"""
from 通用 import *
from math import sqrt,asin,degrees
def check():
    rows=[]
    k=L['slope_mm_per_rad']/L['radius']
    mu=spec.get('mechanics',{}).get('mu_cam',.16)
    re=S['Roverkey']
    current=S['key_rear']
    retained=S['band_recess']['wall_start_s']
    for idx,(width,slot)in enumerate(zip(S['key_widths'],S['slot_widths'])):
        # Earliest bank contact is on a corner. Full-face area assumes redistribution.
        tip=degrees(asin(.5*slot/re)-asin(.5*width/re))
        upper=sqrt(re*re-(.5*slot)**2)
        lower=sqrt(S['Rsocket']**2-(.5*slot)**2)
        for D in (4.10,6.,7.85,10.,12.5,S['shoulder']):
            # The socket opens into the gasket cavity at 13.843 mm.
            front=max(S['key_front'],D-13.843)
            back=min(current,D-S['entry_chamfer'])
            backed=min(retained,back)
            h=upper-lower
            effective=max(0.,backed-front)
            assert effective>0.
            for axial in (25.,100.,150.):
                torque=axial*L['radius']*(k+mu)/(1.-mu*k)
                ft=torque/(.5*(lower+upper))
                rows.append(dict(key_index=idx+1,reference_rotation_deg=S['N_angles_deg'][idx],
                    first_nominal_corner_deg=tip,core_depth_mm=D,shaft_load_scenario_N=axial,
                    projected_radial_height_mm=h,geometric_axial_overlap_mm=back-front,
                    fully_supported_length_mm=effective,total_torque_Nmm=torque,
                    single_key_flank_mean_MPa=ft/(h*effective),single_key_root_shear_MPa=ft/(width*effective)))
    savecsv(mechanics/'外键传矩情景.csv',rows)
    first=min(q['first_nominal_corner_deg']for q in rows)
    onset=max(q['first_nominal_corner_deg']for q in rows)
    p=[q for q in rows if q['key_index']==2 and q['core_depth_mm']==S['shoulder'] and q['shaft_load_scenario_N']==100.][0]
    dump(mechanics/'外键与导向.json',dict(start_of_corner_contact_deg=first,master_key_corner_deg=onset,
        key_station_overlap_above_recess_mm=current-retained,at_shoulder_with_single_secondary_key=p,
        note='插座键槽圆柱段截至 s=13.843。入口倒角和后开退让槽下 0.072 mm 键段均不计承压贡献。假定整份后止推传矩只由一个键接收，压力按该键剩余投影面均摊。边角先接，未解局部接触。浅插深高载只用于几何对照。'))
if __name__=='__main__':check()
