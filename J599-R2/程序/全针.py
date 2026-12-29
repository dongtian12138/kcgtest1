"""Installed /58-360 pins and interchangeable plug seal geometry for configuration C."""
from 几何库 import *
import 几何库 as cad
from 插芯 import positions,mask_part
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

def build():
    free=json.loads((data/'备选/装针胶件截面.json').read_text())
    lip=prof(free['lip_rz'])
    wall=free['support_wall_rz']
    a=B['lip_c'];b=B['pin_support']
    def extend(p,q):return (np.array(p)+.01*(np.array(p)-np.array(q))/np.linalg.norm(np.array(p)-np.array(q))).tolist()
    tool=prof([(0,a-.02),extend(wall[0],wall[1]),*wall[1:-1],extend(wall[-1],wall[-2]),(0,b+.02)])
    back=mask_part(15.76,a,b,tool)
    cut=sum(np.pi*(z1-z0)*(r0*r0+r0*r1+r1*r1)/3 for (r0,z0),(r1,z1)in zip(wall,wall[1:]))
    exact=np.pi*15.76**2*(b-a)-len(positions())*cut
    assert abs(shapeProps(back)['volume_mm3']-exact)<1.e-5
    assert abs(back.BoundingBox().zmax-b)<.00001
    ps=shaft()
    t=positions()
    ns=data/'备选/插针';logs=root/'验证/备选针'
    for p in (ns,logs):p.mkdir(exist_ok=True,parents=True)
    orig=cad.partpath,cad.datalog
    try:
        cad.partpath,cad.datalog=ns,logs
        export('P26_pin',ps,'plug','copper','#eab552',translations=t)
        export('P26_lip_full',lip,'plug','seal','#259567',translations=t)
        export('P26_seal_support_full',back,'plug','seal','#2f9362')
        cq.exporters.export(shaft(True),str(ns/'Pin_free.step'))
        from 插芯 import leaf
        cq.exporters.export(leaf(),str(ns/'Leaf_free.step'))
    finally:cad.partpath,cad.datalog=orig
    # Check each different interface at an interior and a peripheral cavity.
    # The collars fit a different pocket from the pin working diameter.
    ret=load('P26_collet')
    insert=load('P26_insert')
    grommet=load('P26_grommet')
    measures={}
    for i in (np.linalg.norm(t,axis=1).argmin(),np.linalg.norm(t,axis=1).argmax()):
        p=ps.translate(tuple(t[i]))
        for name,obj in [('insert',insert),('support',back),('lip',lip.translate(tuple(t[i]))),('collet',ret.translate(tuple(t[i]))),('rear_seal',grommet)]:
            v=p.intersect(obj)
            measures[f'{i+1}_{name}']=v.Volume() if v.Solids() else 0.
            assert measures[f'{i+1}_{name}']<1.e-8,(i,name,v.Volume())
    d=np.linalg.norm(t[:,None,:]-t[None,:,:],axis=-1);np.fill_diagonal(d,np.inf)
    orig=sum(json.loads((datalog/('P26_'+k+'.json')).read_text())['volume_mm3']*n for k,n in [('lip',128),('seal_support',1)])
    installed=sum(json.loads((logs/('P26_'+k+'_full.json')).read_text())['volume_mm3']*n for k,n in [('lip',128),('seal_support',1)])
    report=dict(stationary_pin_overlap_mm3=measures,individual_collar_gap_mm=d.min()-2*B['shoulder_radius'],
                free_seal_volume_mm3=orig,installed_seal_volume_mm3=installed,rel_volume_change=installed/orig-1.,
                collar_start_mm=B['pin_z']+.2975*25.4-B['shoulder_length'],insert_pocket_start_mm=16.21,
                stop_pin_depth_mm=S['shoulder']-B['pin_z'],cup_bottom_clearance_mm=B['cup_depth']-S['shoulder']+B['pin_z'])
    assert min(report['individual_collar_gap_mm'],report['collar_start_mm']-16.210,report['cup_bottom_clearance_mm'])>0
    assert abs(report['rel_volume_change'])<.003
    print(report,flush=True)
    (root/'验证/几何/装针静态复核.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':build()
