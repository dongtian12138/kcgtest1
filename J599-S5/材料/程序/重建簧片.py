"""Rebuild the 36-tab shield plus condensed stiffness test pieces, before force analysis."""
from 材料参数 import *
from 双槽形状 import cq,split_leaf
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
def properties(s):
    u=GProp_GProps()
    BRepGProp.VolumeProperties_s(s.wrapped,u,1.e-7,True,False)
    I=u.MatrixOfInertia()
    return dict(volume_mm3=u.Mass(),com_mm=list(u.CentreOfMass().Coord()),
                inertia_mm5=[[I.Value(i+1,j+1) for j in range(3)] for i in range(3)])
def save(part,path,n):
    assert part.isValid() and len(part.Solids())==n
    cq.exporters.export(part,str(path))
    x=cq.importers.importStep(str(path)).val()
    assert x.isValid() and len(x.Solids())==n
    pr=properties(part);vol=pr['volume_mm3']
    err=abs(properties(x)['volume_mm3']/vol-1.)
    assert vol>0 and err<1.e-6
    box=part.BoundingBox()
    pr.update(name=path.stem,material='copper',group='plug',color='#bf9f67',n=n,valid=True,volume_read_error=err,
              bounds_mm=[[float(getattr(box,k+end)) for k in 'xyz'] for end in ['min','max']])
    return pr
def rotate(tab,deg):return tab.rotate((0,0,0),(0,0,1),deg)
def shield(crest=S['band_crest_mm'],t=S['band_thickness']):
    p=profile(crest)
    line=[(float(r),float(z)) for z,r in p]
    span=S['band_span_deg'];n=S['band_segments'];phase=S['band_pitch_phase_deg']
    shape=line+[(r-t,z) for r,z in line[::-1]]
    assert min(r for r,z in shape)>=S['band_base_r']
    arm=cq.Workplane('XZ').polyline(shape).close().revolve(span,(0,0),(0,1)).val()
    tab=rotate(arm,-span/2)
    info=save(tab,profstep(crest,t),1)
    if (crest,t)!=(S['band_crest_mm'],S['band_thickness']):return
    dump(geo/'屏蔽簧参数.json',dict(band_crest_mm=crest,band_profile_mm=p.tolist(),band_thickness=t,band_segments=n,band_span_deg=span,
          band_pitch_phase_deg=phase,band_heel_mm=float(p[-1,0]),band_base_r=S['band_base_r'],band_range=S['band_range'],
          key_clearance_mm=float(p[0,0]-S['key_rear']),lead_secant_deg=math.degrees(math.atan2(p[:,1].max()-p[0,1],crest-p[0,0]))))
    many=cq.Compound.makeCompound([rotate(tab,phase+360*i/n) for i in range(n)])
    q=save(many,cad/'components/P26_shield.step',n)
    assert abs(q['volume_mm3']/info['volume_mm3']-n)<1.e-7
    dump(geo/'P26_shield.json',q)
    print('shield',round(q['volume_mm3'],6),'mm3,',q['volume_read_error'],'readback error')
def leaves():
    v=[]
    for t in (.12,.14,.15):
        # Keep the spherical pin, free working bore, slot, root bore and hood unchanged.
        L=split_leaf(dict(B,leaf_t=t))
        q=save(L,leafstep(t),1)
        v.append(dict(leaf_t_mm=t,volume_mm3=q['volume_mm3'],volume_read_error=q['volume_read_error'],
           outside_at_lip_mm=B['leaf_r']+t,outside_at_root_mm=B['leaf_base_r']+t))
    dump(geo/'22D夹簧试件.json',v)
if __name__=='__main__':
    shield()
    leaves()
    for c,t in [(10.505,.107),(9.8,.107),(9.45,.10),(9.45,.115)]:shield(c,t)
