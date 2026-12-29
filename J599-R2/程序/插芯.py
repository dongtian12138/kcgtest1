"""Open insert cavities. Optional metallic socket tubes are isolated from the main bill of materials."""
from 几何库 import *
import 几何库 as cad
def positions():
    xy=read_axes()
    return np.c_[xy,np.zeros(len(xy))]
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
def plastic():
    # Two accessible front/rear regions. All holes are actually cut through the inserts.
    fi=B['socket_face'];z=B['cup_entry'];re=23.30
    insert=mask_part(S['Rinsert'],-fi,-z,tooling())
    export('S20_face',insert,'socket','insulator','#889a93')
    rear=mask_part(S['Rinsert'],-z,-re,cylinder(.790,-z+.01,-re-.01))
    export('S20_insert',rear,'socket','insulator','#79998f')
    b=B['pin_support']
    p=mask_part(15.86,b,23.20,prof([(0,b-.01),(.395,b-.01),(.395,16.210),(.790,16.210),(.790,23.22),(0,23.22)]))
    export('P26_insert',p,'plug','insulator','#77978b')

def optional():
    old=(cad.partpath,cad.datalog)
    try:
        cad.partpath=data/'备选/插孔'
        cad.datalog=root/'验证/备选'
        for p in (cad.partpath,cad.datalog):p.mkdir(exist_ok=True,parents=True)
        t=positions()
        export('S20_hood',hood(),'socket','steel','#c9cdcc',translations=t)
        export('S20_sleeve',barrel(),'socket','copper','#d7a044',translations=t)
        f=leaf()
        export('S20_leaf',repeated(f,B['leaf_count']),'socket','copper','#efb54c',B['leaf_count'],translations=t)
        for a,b in [(hood(),barrel()),(f,barrel()),(f,hood())]:
            x=a.intersect(b)
            assert not x.Solids() or x.Volume()<1e-8
    finally:cad.partpath,cad.datalog=old
if __name__=='__main__':
    if 'optional' in sys.argv or len(sys.argv)==1:optional()
    if 'plastic' in sys.argv or len(sys.argv)==1:plastic()
    cq.exporters.export(tooling(),str(data/'CAD/Entry_void.step'))
