"""Static orthogonal sections of the offline display mount. No registration
re-estimation, no physical camera move, no mass added to the plant."""
from pathlib import Path
import os,sys,numpy as np
from shapely.geometry import Polygon,box
from shapely.ops import unary_union
from 安装核对 import geo,save,sha
def audit(model,viewer,dest):
    sys.path.insert(0,str(model))
    from twin.arm import H_B,B_W
    view=viewer/'回放数据';mount=Path(__file__).with_name('腕座.js')
    text=mount.read_text()
    for part in ('V(24,0,z)','rim(-20),b=rim(-10)','path.lineTo(-90,59);path.lineTo(-79.5,59)',
            'path.lineTo(-79.5,65)','depth:12','translate(0,0,-6)'):
        assert text.count(part)==1,part
    page=(view/'装配.js').read_text()
    assert '[0,0,-12],[48,43,28]'in page and '[0,0,-8],[48.4,43.4,.6]'in page
    A=H_B@B_W
    assert np.allclose(A[:3,3],[-150.,0.,60.])and np.allclose(A[:3,1],[0.,1.,0.])
    layers,detail=geo(view);flange=layers['plate']
    rims=flange[np.all(abs(flange[:,:,2]-59.)<1.e-5,axis=1)]
    pieces=[Polygon(x[:,:2])for x in rims]
    ring=unary_union([x for x in pieces if x.is_valid and x.area>1.e-8])
    shelf=box(-90.,-6.,-79.5,6.)
    a=ring.intersection(shelf).area
    # Contact surface is the plane x=24 on the camera body. Remove a
    # 3 mm zone on every edge of that rectangular face for the fillets.
    base=box(-21.5+3.,-26.+3.,21.5-3.,2.-3.)
    surface=box(-6.,-20.,6.,-10.)
    b=surface.intersection(base).area
    points=np.array([[24,y,z,1.]for y in (-6.,6.) for z in (-20.,-10.)])
    local=(points@A.T)@np.linalg.inv(A).T
    assert abs(local[:,0]-24.).max()<1.e-8
    assert a>1. and b==120.
    assert np.all(flange[:,:,2]<=59.00001)
    assert np.min(flange[:,:,0])>-90. and np.min(layers['coupler'][:,:,0])>-79.5
    rec=dict(source=sha(mount),scene=sha(view/'装配.js'),assembly_data=sha(view/'腕座.js'),plate_z_mm=59.,
        nominal_footprint_mm2=shelf.area,plate_overlap_mm2=float(a),body_side_area_mm2=float(b),
        body_local_x_mm=24.,coupler_x_clearance_mm=float(np.min(layers['coupler'][:,:,0])+79.5),
        camera_xmat=A.tolist(),program=sha(Path(__file__)),
        scope='Display assembly and ideal camera housing face. Not an as-built bracket drawing or a load rating.')
    save(dest/'支架贴合.json',rec)
    print('plate / camera / clearance',a,b,rec['coupler_x_clearance_mm'])
if __name__=='__main__':
    if not __debug__:raise SystemExit('checks required')
    audit(*[Path(p).resolve()for p in sys.argv[1:]])
