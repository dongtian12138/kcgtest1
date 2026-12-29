"""J599 shell, one fluted coupling sleeve and its keyed inner pocket."""
from 几何库 import *
import sys
bb,dd=pair()
L=config['ratchet'];U=S['grip']
al='#c6c1b5'
def body20():
    r=bb.minor;R=S['Rsocket'];c=S['entry_chamfer'];bk=S['flange_end'];fh=bk-S['flange_thickness']
    end=S['socket_length']-S['rear_land']-S['socket_rear_thread_length']
    assert 18.82<=fh<=20.07 and 2.1<=bk-fh<=3.2 and end>bk+.2
    wall=prof([(r,0),(r,9.116),(19.7866,9.42),(19.7866,11.2014),(20.5994,11.9),(20.5994,fh+.16),
              (19.94,fh+.2),(19.94,bk),(18.75,bk),(18.75,end-.20),(18.4,end),(15.94,end),
              (15.94,S['seal_pocket']),(S['seal_r_outer'],S['seal_pocket']),(S['seal_r_outer'],13.843),
              (R,13.843),(R,c),(R+c,0)],-1)
    # Cylindrical shell with four planar cutaways extending to the flange face.
    flats=[rotation(cq.Solid.makeBox(4.,24.,fh-16.22,V(19.05,-12.,-fh)),45.+k*90) for k in range(4)]
    wall=wall.cut(*flats)
    cuts=[keyed(17.,S['Rslot'],w,-13.926,.08,90+ang) for w,ang in zip(S['slot_widths'],S['N_angles_deg'])]
    wall=wall.cut(*cuts)
    wall=wall.fuse(flange_plate(),tol=1.e-7).clean()
    print('socket base',wall.isValid(),len(wall.Solids()),flush=True)
    return export('S20_housing',major_faces(wall,bb),'socket','aluminum',al)
def body26():
    co=S['collar_z'];r1,r2,r3=S['collar_r'];r=S['Rguide']
    end=S['plug_length']-S['rear_land']-S['rear_thread_length']
    land=L['hub_radius'];arr=S['band_range'];groove=L['stop_groove_radius'];a,b=L['stop_groove']
    contour=[(17.107,0),(r,0),(r,arr[0]-.02),(17.35,arr[0]-.02),(17.35,arr[1]+.02),
        (17.4117,arr[1]+.02),(17.4117,14.78),(17.6657,co[0]),(r1,co[0]),(r1,co[1]),
        (r2,co[1]),(r2,co[2]),(r3,co[2]),(r3,co[3]),(land,co[3]),(land,a),
        (groove,a),(groove,b),(land,b),(land,end-.27),(18.67,end),
        (15.94,end),(15.94,15.0114),(S['Rinside'],15.0114),(S['Rinside'],2.03+17.107-S['Rinside']),(17.107,2.03)]
    tube=prof(contour)
    keys=[keyed(r-.12,S['Roverkey'],width,S['key_front'],S['key_rear'],90+ang) for width,ang in zip(S['key_widths'],S['N_angles_deg'])]
    # A single rear master lug for the stationary ring. It lies inside the wave washer bore.
    keys.append(keyed(groove-.08,L['key_top'],L['key_width'],20.68,end-.22,L['key_angle']))
    tube=tube.fuse(*keys).clean()
    print('plug base',tube.isValid(),len(tube.Solids()),flush=True)
    return export('P26_housing',tube,'plug','aluminum',al)
def sleeve():
    nose=S['ring_front'];rear=S['ring_end'];r=S['ring_out'];rn=U['nose_radius'];rb=U['back_radius']
    lo,hi=S['nut_inner_flange'];R=S['ring_relief_radius'];rh=S['nut_lip_r']
    # Split front thread, thrust lip, spring pocket and rear skirt. The outer band
    # is milled from the same metal as the internal three starts.
    z=U['pocket_face'];rr=U['pocket_r']
    outline=[(21.0693,nose),(rn-.06,nose),(rn,nose+.06),(rn,S['ring_step']),
        (r,U['chamfer_end']),(r,U['ridge_end']),(rb,U['chamfer_back']),
        (rb,rear-.18),(rb-.18,rear),(rr+.15,rear),(rr,rear-.15),
        (rr,z),(R,z),(R,hi),(rh,hi),(rh,lo),(R,lo),(R,14.96),(dd.major,14.96),(dd.major,6.365),(21.0693,6.365)]
    blank=prof(outline)
    k=U['pocket_key_width']
    ways=[rotation(cq.Solid.makeBox(U['pocket_key_r']-rr+.3,k,rear-z+.12,V(rr-.3,-k/2,z+.03)),360.*i/L['n_dogs']) for i in range(L['n_dogs'])]
    blank=blank.cut(*ways)
    assert blank.isValid()
    # Round-ended axial scallops. A radial end mill produces the observed U outline.
    w=U['flat_width']/2;e=U['flat_end']-w;u0=U['flat_bottom']
    cutter=(cq.Workplane('YZ',origin=(u0,0,0)).moveTo(-w,5.67).lineTo(w,5.67).lineTo(w,e)
            .threePointArc((0,e+w),(-w,e)).close().extrude(2.60).val())
    phase=U['slot_phase_deg'];ng=U['sectors']
    blank=blank.cut(*[rotation(cutter,phase+j*360./ng)for j in range(ng)])
    # Straight V cuts with a narrow flat land between cuts, terminating on both bevels.
    depth=U['flute_depth'];angle=U['flute_opening_deg']*pi/360.
    rootrad=r-depth;span=r*math.sin(angle)*(r+.3-rootrad)/(r*math.cos(angle)-rootrad)
    groove=(cq.Workplane('XY',origin=(0,0,6.12)).polyline([(rootrad,0),(r+.3,span),(r+.3,-span)]).close().extrude(10.35).val())
    m=U['n_per_sector'];flutes=[]
    for i in range(ng):
        for j in range(m):
            a=phase+(i+.5)*360/ng+(j-.5*(m-1))*U['flute_pitch_deg']
            flutes.append(rotation(groove,a))
    print('cut',len(flutes),'flutes',flush=True)
    blank=blank.cut(*flutes)
    print('sleeve',blank.isValid(),len(blank.Solids()),len(blank.Faces()),flush=True)
    return export('P26_coupling_ring',major_faces(blank,dd),'ring','aluminum','#c8c3b8')
def markings():
    for name,z,col in [('red',S['band_red'],'#b81e2e'),('blue',S['band_blue'],'#1699dc')]:
        export('S20_'+name,annulus(20.5994,20.611,-z[1],-z[0]),'socket','ink',col)
    export('P26_mark',annulus(U['nose_radius'],U['nose_radius']+.014,*U['blue']),'ring','ink','#139ce4')
if __name__=='__main__':
    for key,f in [('marks',markings),('shell',body26),('socket',body20),('nut',sleeve)]:
        if len(sys.argv)==1 or key in sys.argv:f()
