"""Rear wire seals and face bosses for the photograph-matched, unpopulated pair."""
from 几何库 import *
A=np.c_[read_axes(),np.zeros(128)]
def array_cut(blank,tool):
    return blank.cut(*[tool.translate(tuple(v)) for v in A])
def rear(code,sign,lo,hi):
    side='plug' if sign>0 else 'socket'
    outer=15.83
    # Green surface surrounded by a pale backing rim. Both measurement
    # photos resolve an entrance flare. Depth and throat remain fit parameters.
    ref=S['exit']
    rt=ref['throat_r'];re=ref['outer_r']
    cutter=prof([(0,lo-.04),(.54,lo-.04),(.54,hi-.88),(rt,hi-.55),
                 (rt,hi-.34),(re-.09,hi-.04),(re,hi),(re,hi+.06),(0,hi+.06)],sign)
    grommet=array_cut(cylinder(outer,sign*lo,sign*hi),cutter)
    export(code+'_grommet',grommet,side,'seal','#29af63')
    edge=prof([(15.51,hi),(outer,hi),(outer,hi-.21),(15.924,hi-.21),
        (15.924,hi+.16),(15.70,hi+.16),(15.51,hi+.055)],sign)
    export(code+'_insulator_rim',edge,side,'insulator','#d5dec8')
def face():
    # The original lip used the radius of an inserted metal pin. This part
    # has its UNLOADED aperture; the measured profile of the pin is not used.
    def inner(z):
        low=B['lip_hole_unloaded']/2
        return low+(B['lip_funnel_end_radius']-low)*max(0,z-B['lip_funnel_start'])/(B['pin_support']-B['lip_funnel_start'])
    R=B['lip_d']/2;r=B['lip_hole_unloaded']/2
    z0=B['lip_a'];z1=B['lip_b'];z2=B['lip_c'];z3=B['pin_support']
    lip=(cq.Workplane('XZ').moveTo(r,z0).lineTo(R-.068,z0)
         .threePointArc((R-.01992,z0+.01992),(R,z0+.068)).lineTo(R,z1)
         .lineTo(B['lip_base_d']/2,z2).lineTo(inner(z2),z2).lineTo(r,B['lip_funnel_start'])
         .close().revolve(360,(0,0),(0,1)).val())
    export('P26_lip',lip,'plug','seal','#259567',translations=A)
    tool=prof([(0,z2-.04),(inner(z2-.04),z2-.04),(inner(z3+.04),z3+.04),(0,z3+.04)])
    backing=array_cut(cylinder(15.76,z2,z3),tool)
    export('P26_seal_support',backing,'plug','seal','#2f9362')
if __name__=='__main__':
    rear('P26',1,23.20,30.31)
    rear('S20',-1,23.30,30.72)
    face()
