"""Shield, peripheral seal and representative two-row anti-rotation device."""
from 几何库 import *
from j599.lock import profile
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
def markings():
    # Printed films keep separate IDs, do not add mass or a collision step.
    export('S20_red',annulus(20.5994,20.606,-12.675,-11.904),'socket','ink','#d13934')
    export('S20_blue',annulus(20.5994,20.606,-14.12,-13.30),'socket','ink','#315489')
    export('P26_mark',annulus(22.2,22.208,2.61,3.39),'ring','ink','#325c89')
def clicks():
    base=18.98
    n=G['teeth_per_row']
    spring=[];spheres=[]
    for j,(z0,z1) in enumerate(G['rows_z']):
        polar=[((i+j)*pi/n,G['Rpeak'] if i%2 else G['Rroot']) for i in range(2*n)]
        teeth=cq.Workplane('XY',origin=(0,0,z0)).polyline([(r*math.cos(t),r*math.sin(t)) for t,r in polar]).close().extrude(z1-z0).val()
        teeth=teeth.cut(cylinder(base,z0-.1,z1+.1))
        export('P26_crown_'+str(j+1),teeth,'plug','aluminum','#96887c')
        z=G['balls_z'][j]
        r=profile(0.,j)[0][0]
        R=G['Rball']
        ball=cq.Solid.makeSphere(R,(r,0,z),angleDegrees1=-90,angleDegrees2=90)
        end=S['ring_relief_radius']
        # Plunger coaxial with the radius, a flat-ended backing against the spring follower.
        shoe=cq.Solid.makeCylinder(.212,end-r-R+.003,(r+R,0,z),(1,0,0)).intersect(cylinder(end,z-1,z+1))
        for k in range(G['balls_per_row']):
            spheres.append(rotation(ball,360*k/G['balls_per_row']))
            spring.append(rotation(shoe,360*k/G['balls_per_row']))
        assert ball.intersect(teeth).Volume()<1.e-8
    export('P26_pawls',cq.Compound.makeCompound(spheres),'ring','steel','#ced1d5',len(spheres))
    export('P26_followers',cq.Compound.makeCompound(spring),'ring','steel','#7b8990',len(spring))
if __name__=='__main__':
    shields();gasket();markings();clicks()

