"""Functional /20 and /26 reconstruction. All positive plug coordinates go to the wire end.
Keep the OEM gripping envelope. The internal moving stack is one disclosed concept.
"""
from 几何库 import *
from te38999.detent import outline
bb,dd=pair();L=config['ratchet'];U=S['grip']
al='#cbc8bd'
def flange():
    a=S['flange_width']/2;z=-S['flange_end'];w=S['flange_thickness']
    p=cq.Solid.makeBox(2*a,2*a,w,V(-a,-a,z)).intersect(cylinder(S['flange_clip_circle'],z-.2,z+w+.2))
    tools=[cylinder(18.90,z-1,z+w+1)]
    centre=sum(S['flange_hole_pitch'])/4
    for i in [-1,1]:
        for j in [-1,1]:
            tool=cq.Workplane('XY',origin=(i*centre,j*centre,z-1)).slot2D(S['flange_slot_total'],S['flange_slot_width'],45*i*j).extrude(w+2).val()
            tools.append(tool)
    return p.cut(*tools)
def socket():
    r=bb.minor;R=S['Rsocket'];c=S['entry_chamfer'];bk=S['flange_end'];fh=bk-S['flange_thickness']
    end=S['socket_length']-S['rear_land']-S['socket_rear_thread_length']
    assert 18.82<=fh<=20.07 and 2.1<=bk-fh<=3.2 and end>bk+.09
    wall=prof([(r,0),(r,9.116),(19.7866,9.42),(19.7866,11.2014),(20.5994,11.9),(20.5994,fh-.60),
              (21.1994,fh),(21.1994,fh+.16),(19.0246,fh+.21),(19.0246,bk+.025),(18.95,end-.02),(18.4,end),
              (15.94,end),(15.94,S['seal_pocket']),(S['seal_r_outer'],S['seal_pocket']),(S['seal_r_outer'],13.843),
              (R,13.843),(R,c),(R+c,0)],-1)
    flats=[rotation(cq.Solid.makeBox(4.,24.,fh-16.22,V(19.05,-12.,-fh)),45.+k*90)for k in range(4)]
    cuts=[keyed(17.,S['Rslot'],w,-13.926,.08,90+ang) for w,ang in zip(S['slot_widths'],S['N_angles_deg'])]
    wall=wall.cut(*flats).cut(*cuts).fuse(flange(),tol=1.e-7).clean()
    export('S20_housing',major_faces(wall,bb),'socket','aluminum',al)
def core():
    end=S['plug_length']-S['rear_land']-S['rear_thread_length'];g=L['groove_start'];h=L['groove_end']
    a=S['Rguide']
    # Outer rim, shield pocket, shoulder, two tracks, keeper groove, wire interface.
    p=[(17.1069,0),(a,0),(a,7.6454),(17.35,7.6454),(17.35,13.8684),(17.4117,13.8684),
       (17.4117,14.7574)]
    ring=cq.Workplane('XZ').polyline(p).threePointArc((17.6657-.254/math.sqrt(2),14.7574+.254/math.sqrt(2)),(17.6657,15.0114))
    for v in [(19.9644,15.0114),(19.9644,15.48),(19.21,15.48),(19.21,g),
        (L['groove_r'],g),(L['groove_r'],h),(19.1516,h),(19.1516,21.6916)]:ring=ring.lineTo(*v)
    ring=ring.threePointArc((19.0754+.0762/math.sqrt(2),21.6916+.0762/math.sqrt(2)),(19.0754,21.7678))
    for v in [(18.4531,21.7678),(18.4531,end),(15.94,end),(15.94,15.0114),(16.002,15.0114),(16.002,3.1369),(17.1069,2.032)]:ring=ring.lineTo(*v)
    tube=ring.close().revolve(360,(0,0),(0,1)).val()
    keys=[keyed(a-.12,S['Roverkey'],width,S['key_front'],S['key_rear'],90+ang) for width,ang in zip(S['key_widths'],S['N_angles_deg'])]
    tube=tube.fuse(*keys).clean()
    # One continuous shell. Keep a second file showing the two tooth profiles for a radial gauge.
    tracks=[]
    for j,(lo,hi)in enumerate(L['rows_s']):
        path=outline(j)
        piece=cq.Workplane('XY',origin=(0.,0.,lo)).polyline(list(map(tuple,path))).close().extrude(hi-lo).val()
        tracks.append(piece.cut(cylinder(19.16,lo-.02,hi+.02)))
    cq.exporters.export(cq.Compound.makeCompound(tracks),str(data/'CAD/Teeth_gauge.step'))
    export('P26_housing',tube.fuse(*tracks,tol=1.e-7).clean(),'plug','aluminum',al)
def sleeve():
    a=S['ring_front'];rr=U['relief_r'];x0=U['nose_radius'];lo=S['ring_step'];rf=U['fillet_radius'];rt=U['front_chamfer_r']
    def arc(u):return (x0+rf-math.sqrt(rf**2-(u-lo)**2),u)
    q=cq.Workplane('XZ').moveTo(21.0693,a).lineTo(x0,a).lineTo(x0,lo)
    q=q.threePointArc(arc(6.0),(rt,U['chamfer_front']))
    for pt in [(S['ring_out'],U['full_diameter_from']),(S['ring_out'],U['full_diameter_to']),(rt,U['chamfer_rear']),
        (21.5011,U['chamfer_rear']),(21.5011,S['ring_end']),(19.6088,S['ring_end'])]:
        q=q.lineTo(*pt)
    q=q.threePointArc((19.6088-.0762/math.sqrt(2),21.4376+.0762/math.sqrt(2)),(19.5326,21.4376)).lineTo(19.5326,21.336)
    for pt in [(19.62,21.2598),(rr,21.2598),(rr,15.115),(20.225,15.115),(20.225,14.96),
               (dd.major,14.96),(dd.major,6.365),(21.0693,6.365)]:q=q.lineTo(*pt)
    body=q.close().revolve(360,(0,0),(0,1)).val()
    tool=cq.Solid.makeBox(2.,U['cut_width'],16.,V(U['cut_plane'],-U['cut_width']/2.,5.98))
    body=body.cut(*[rotation(tool,45*i)for i in range(8)])
    rib=cq.Solid.makeBox(.56,L['rib_width'],5.42,V(21.02,-L['rib_width']/2,15.37))
    body=body.fuse(*[rotation(rib,a)for a in L['rib_deg']]).clean()
    assert body.isValid() and len(body.Solids())==1
    export('P26_coupling_ring',major_faces(body,dd),'ring','aluminum',al)
def markings():
    for name,z,col in [('red',S['band_red'],'#b62d37'),('blue',S['band_blue'],'#2a6b95')]:
        export('S20_'+name,annulus(20.5994,20.611,-z[1],-z[0]),'socket','ink',col)
    export('P26_mark',annulus(22.1996,22.212,2.72,4.78),'ring','ink','#2a6b95')
if __name__=='__main__':
    for key,f in [('core',core),('ring',sleeve),('socket',socket),('marks',markings)]:
        if len(sys.argv)==1 or key in sys.argv:f()
