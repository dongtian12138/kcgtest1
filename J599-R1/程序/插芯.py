"""Contact #22D inserted in the elastomer. Source data in spec.json. Lengths mm."""
from 几何库 import *
from j599.spec import read_axes
def positions():
    xy=read_axes()
    return np.c_[xy,np.zeros(len(xy))]
def shaft(short=False):
    r=B['pin_d']/2;R=B['pin_tip_arc_radius'];flat=B['pin_tip_flat_d']/2
    phi=math.acos(1-(r-flat)/R)
    z=B['pin_z']; zt=z+R*math.sin(phi)
    arc=(r-R+R*math.cos(.5*phi),zt-R*math.sin(.5*phi))
    pin=cq.Workplane('XZ').moveTo(0,z).lineTo(flat,z).threePointArc(arc,(r,zt))
    if short:return pin.lineTo(r,B['pin_support']).lineTo(0,B['pin_support']).close().revolve(360,(0,0),(0,1)).val()
    c=B['shoulder_radius'];front=z+.2975*25.4;z2=z+B['pin_length']
    R1=B['pin_barrel_radius'];ri=B['pin_hole_radius'];l=B['shoulder_length']
    for pt in [(r,front-l),(c,front-l),(c,front),(R1,front),(R1,z2-.09),(R1-.09,z2),
               (ri+.035,z2),(ri,z2-.06),(ri,z2-3.83),(0,z2-4.095)]:
        pin=pin.lineTo(*pt)
    shape=pin.close().revolve(360,(0,0),(0,1)).val()
    observation=cq.Solid.makeCylinder(.248,1.,V(0,0,z2-3.19),V(0,1,0))
    return shape.cut(observation)
def seal_inner(s):
    a=B['lip_funnel_start']
    r=B['pin_d']/2
    return r+(B['lip_funnel_end_radius']-r)*max(0.,s-a)/(B['pin_support']-a)
def lip():
    # Installed aperture stretches over the pin. Rest aperture is modelled separately in the material file.
    R=B['lip_d']/2; r=B['pin_d']/2;z0=B['lip_a'];z1=B['lip_b'];z2=B['lip_c']
    return cq.Workplane('XZ').moveTo(r,z0).lineTo(R-.068,z0).threePointArc((R-.01992,z0+.01992),(R,z0+.068)).lineTo(R,z1).lineTo(B['lip_base_d']/2,z2).lineTo(seal_inner(z2),z2).lineTo(r,B['lip_funnel_start']).close().revolve(360,(0,0),(0,1)).val()
def leaf():
    a=B['leaf_start']; b=B['leaf_s']; c=b+B['leaf_axial_flat']; d=B['leaf_end']
    r=B['leaf_r']; t=B['leaf_t']
    line=[(B['leaf_mouth_r'],a),(r,b),(r,c),(B['leaf_base_r'],d)]
    # A lead-in OUTSIDE the spring had bottomed on the hood in the first prototype.
    # Chamfer only the inside. The forward land and tip share one OD.
    shape=prof(line+[(B['leaf_base_r']+t,d),(r+t,c),(B['leaf_outside_at_lead'],a)],-1,angle=B['leaf_arc_deg'])
    return rotation(shape,-B['leaf_arc_deg']/2)
def hood():
    a=B['cup_entry'];Re=B['cup_opening_d']/2;R=B['cup_throat_d']/2;b=a+Re-R
    return prof([(Re,a),(R,b),(R,b+.09),(B['cup_shell_inner'],1.805),(B['cup_shell_inner'],B['base_hoop_end']),
                 (B['cup_outer_radius'],B['base_hoop_end']),(B['cup_outer_radius'],a+.055),(B['cup_outer_radius']-.055,a)],-1)
def barrel():
    a=B['leaf_end'];h=B['base_hoop_end'];r=B['leaf_base_r'];k=B['cup_depth']
    end=B['cup_entry']+B['socket_length'];collar=B['cup_entry']+.621*25.4
    c=B['shoulder_radius'];R=B['pin_barrel_radius'];ri=B['wire_bore_radius']
    o=prof([(r,a),(B['cup_shell_inner'],a),(B['cup_shell_inner'],h),(R,h),(R,collar-B['shoulder_length']),
            (c,collar-B['shoulder_length']),(c,collar),(R,collar),(R,end-.09),(R-.09,end),
            (ri+.035,end),(ri,end-.06),(ri,end-3.83),(0,end-4.095),(0,k+.26),(r,k)],-1)
    return o.cut(cq.Solid.makeCylinder(.248,1.,V(0,0,-end+3.19),V(0,1,0)))
def tooling():
    z=B['socket_face'];a=z+B['land'];r=B['entry_d']/2;r0=B['bore_d']/2;c=a+(r-r0)
    return prof([(0,z-.2),(r,z-.2),(r,a),(r0,c),(r0,B['cup_entry']),(0,B['cup_entry'])],-1)
def mask_part(r,a,b,tool):
    p=cylinder(r,a,b);n=positions()
    t=time.time()
    p=p.cut(*[tool.translate(tuple(v)) for v in n])
    print('pattern',a,b,len(p.Solids()),round(time.time()-t,1),flush=True)
    return p
def seal_support():
    a=B['lip_c'];b=B['pin_support']
    return mask_part(15.76,a,b,prof([(0,a-.06),(seal_inner(a-.06),a-.06),(seal_inner(b+.06),b+.06),(0,b+.06)]))
def plastic():
    # Two accessible front/rear regions. All holes are actually cut through the inserts.
    fi=B['socket_face'];z=B['cup_entry'];re=23.30
    insert=mask_part(S['Rinsert'],-fi,-z,tooling())
    export('S20_face',insert,'socket','insulator','#889a93')
    rear=mask_part(S['Rinsert'],-z,-re,cylinder(.790,-z+.01,-re-.01))
    export('S20_insert',rear,'socket','insulator','#79998f')
    rubber=mask_part(S['Rinsert'],-re,-30.72,cylinder(.54,-re+.02,-31.))
    export('S20_grommet',rubber,'socket','seal','#384846')
    a=B['lip_c'];b=B['pin_support']
    m=seal_support()
    export('P26_seal_support',m,'plug','seal','#348e83')
    p=mask_part(15.86,b,23.20,prof([(0,b-.01),(.395,b-.01),(.395,16.210),(.790,16.210),(.790,23.22),(0,23.22)]))
    export('P26_insert',p,'plug','insulator','#77978b')
    gl=mask_part(15.83,23.20,30.31,cylinder(.54,23.19,30.41))
    export('P26_grommet',gl,'plug','seal','#384846')

def single():
    t=positions()
    ps=shaft()
    export('P26_pin',ps,'plug','copper','#eab552',translations=t)
    export('P26_lip',lip(),'plug','seal','#359a89',translations=t)
    export('S20_hood',hood(),'socket','steel','#c9cdcc',translations=t)
    export('S20_sleeve',barrel(),'socket','copper','#d7a044',translations=t)
    f=leaf()
    export('S20_leaf',repeated(f,B['leaf_count']),'socket','copper','#efb54c',B['leaf_count'],translations=t)
    for name,obj in [('Pin_free',shaft(True)),('Leaf_free',f),('Entry_void',tooling())]:
        cq.exporters.export(obj,str(data/'CAD'/(name+'.step')))
    # The crimp socket, hood and 4 fingers are disjoint except intended attachment faces.
    for a,b in [(ps,lip()),(hood(),barrel()),(f,barrel()),(f,hood())]:
        x=a.intersect(b)
        assert len(x.Solids())==0 or x.Volume()<1e-8,x.Volume()
if __name__=='__main__':
 if 'single' in sys.argv:single()
 if 'plastic' in sys.argv:plastic()
 if 'lip' in sys.argv:
    export('P26_lip',lip(),'plug','seal','#359a89',translations=positions())
    export('P26_seal_support',seal_support(),'plug','seal','#348e83')
 if 'leaf' in sys.argv:
    f=leaf()
    export('S20_leaf',repeated(f,B['leaf_count']),'socket','copper','#efb54c',B['leaf_count'],translations=positions())
    cq.exporters.export(f,str(data/'CAD'/'Leaf_free.step'))

