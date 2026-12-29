"""Shield fingers and peripheral seal in their free shapes."""
from 几何库 import *
def shields():
    # 36 arched cantilevers. Front edge free, bound at heel. The aperture depends on the slot azimuth.
    n=S['band_segments'];lo,hi=S['band_range'];span=7.45
    th=.107
    line=[(17.682,lo),(17.769,lo+.112),(17.949,8.805),(18.09,9.363),(18.181,9.932),
          (S['band_outer_r'],10.505),(18.212,11.078),(18.15,11.649),(18.04,12.21),(17.879,12.76),
          (17.59,13.319),(17.515,13.488)]
    arm=prof(line+[(r-th,z) for r,z in line[::-1]],angle=span)
    rootring=annulus(17.35,17.515,line[-1][1],hi)
    fc=rotation(arm,-span/2)
    cq.exporters.export(fc,str(data/'CAD'/'Shield_tab.step'))
    export('P26_shield',repeated(fc,n,5),'plug','copper','#bf9f67',n)
    export('P26_shield_ring',rootring,'plug','copper','#b8a37b')
def gasket():
    a=S['seal_initial']; b=S['seal_pocket'];r=S['seal_r_inner'];R=S['seal_r_outer']
    # Continuous annular gasket. Pocket and sealing bead anchored separately.
    s=prof([(r,a),(17.94,a),(18.10,a+.20),(18.10,b-.38),(R,b-.38),(R,b),(r,b)],-1)
    export('S20_gasket',s,'socket','seal','#3f5852')

if __name__=='__main__':
    shields();gasket()
