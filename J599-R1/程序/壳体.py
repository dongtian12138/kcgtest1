"""J shell housing /20, /26, captive ring. No connector pose generator."""
from 几何库 import *
import sys
bb,dd=pair()
def body20():
    r=bb.minor;R=S['Rsocket']; c=S['entry_chamfer'];fh=S['flange_end']-S['flange_thickness']
    end=S['socket_length']-S['rear_land']-S['rear_thread_length']
    wall=prof([(r,0),(r,9.116),(19.7866,9.42),(19.7866,11.2014),(20.5994,11.9),(20.5994,fh+.16),
              (19.94,fh+.2),(19.94,19.55),(18.75,19.55),(18.75,end-.4),(18.4,end),(15.94,end),
              (15.94,S['seal_pocket']),(S['seal_r_outer'],S['seal_pocket']),(S['seal_r_outer'],13.843),
              (R,13.843),(R,c),(R+c,0)],-1)
    # Hole head clearances begin behind the red band.
    flats=[rotation(cq.Solid.makeBox(4.,24.,fh-14.2,V(19.05,-12.,-fh)),45.+k*90) for k in range(4)]
    wall=wall.cut(*flats)
    cuts=[keyed(17.,S['Rslot'],w,-13.926,.08,90+ang) for w,ang in zip(S['slot_widths'],S['N_angles_deg'])]
    wall=wall.cut(*cuts)
    wall=wall.fuse(flange_plate(),tol=1e-7).clean()
    print('socket base',wall.isValid(),len(wall.Solids()),flush=True)
    shell=major_faces(wall,bb)
    return export('S20_housing',shell,'socket','aluminum','#abb5b9')

def nut():
    nose=S['ring_front'];rear=S['ring_end'];r=S['ring_out']
    lo,hi=S['nut_inner_flange'];R=S['ring_relief_radius'];rh=S['nut_lip_r']
    # Root entry and run-out are separated from the internal thrust shoulder.
    origin=[(21.0693,nose),(22.20,nose),(22.20,5.742),(22.67,S['ring_step']),(r,7.252),(r,12.95),
            (23.12,13.50),(23.12,13.94),(r,14.49),(r,20.028),(22.67,21.031),
            (21.501,21.031),(21.501,21.515),(21.25,rear),(R,rear),(R,hi),(rh,hi),
            (rh,lo),(R,lo),(R,14.96),(dd.major,14.96),(dd.major,6.365),(21.0693,6.365)]
    blank=prof(origin)
    # Four longitudinal wrench flats, plus interrupted fluting over the grip.
    blank=blank.cut(*[rotation(cq.Solid.makeBox(5.,27.,17.,V(22.375,-13.5,5.25)),30+90*a) for a in range(4)])
    n=96
    # Cut grooves with a cylindrical end mill in both bands. Leave 4 wrench flats intact.
    tools=[]
    for i in range(n):
        ang=360*i/n
        if abs((ang-30+45)%90-45)<21:continue
        tools.append(rotation(cylinder(.315,6.44,21.0).translate((r+.116,0,0)),ang))
    blank=blank.cut(*tools)
    print('nut base',blank.isValid(),len(blank.Solids()),len(blank.Faces()),flush=True)
    return export('P26_coupling_ring',major_faces(blank,dd),'ring','aluminum','#99a6ad')

def body26():
    co=S['collar_z'];r1,r2,r3=S['collar_r'];r=S['Rguide']
    end=S['plug_length']-S['rear_land']-S['rear_thread_length']
    land=18.98;arr=S['band_range'];rteeth=G['Rpeak']
    contour=[(17.107,0),(r,0),(r,arr[0]-.02),(17.35,arr[0]-.02),(17.35,arr[1]+.02),
        (17.4117,arr[1]+.02),(17.4117,14.78),(17.6657,co[0]),(r1,co[0]),(r1,co[1]),
        (r2,co[1]),(r2,co[2]),(r3,co[2]),(r3,co[3]),(land,co[3]),(land,end),
        (15.94,end),(15.94,15.0114),(S['Rinside'],15.0114),(S['Rinside'],2.03+17.107-S['Rinside']),(17.107,2.03)]
    tube=prof(contour)
    keys=[keyed(r-.12,S['Roverkey'],width,S['key_front'],S['key_rear'],90+ang)
          for width,ang in zip(S['key_widths'],S['N_angles_deg'])]
    tube=tube.fuse(*keys).clean()
    print('plug base',tube.isValid(),len(tube.Solids()),flush=True)
    return export('P26_housing',tube,'plug','aluminum','#bcc5c9')

if __name__=='__main__':
 for key,f in [('shell',body26),('nut',nut),('socket',body20)]:
    if len(sys.argv)==1 or key in sys.argv:f()

