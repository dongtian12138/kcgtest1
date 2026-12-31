"""Run the L attachment clearance check with the actual shell interval.
The extra support is independently reported, no change to native grading."""
from 公用 import *
from 指令 import once
base=HERE.parent/'回放'
sys.path.insert(0,str(base))
original=base/'腕座净空.py'
raw=original.read_text()
code=once(raw,"    model_r=math.hypot(z['registered_L']['radial_extent_mm'],z['mount_geometry']['lever_mm']+1.)",'''    release=S5 if z.get('model_id')=='J599-S5.0' else S4
    assert sha(release/'装配/C/model_provenance.json')==sha(m/'model_provenance.json')
    spec0=read(release/'模型/spec.json')['shell']
    r=max(z['registered_L']['radial_extent_mm'],spec0['ring_out'])
    model_r=math.hypot(r,spec0['plug_length']+spec0['ring_free_travel'])
    # Check the vertices of both actual visible meshes over all axial
    # travel. Rotation about the sleeve axis does not change the bound.
    assert model_r>=np.linalg.norm(surface('body')[0],axis=1).max()
    envelope=max(np.linalg.norm(surface('nut')[0]+[0.,0.,y],axis=1).max()
                 for y in [-.5*spec0['ring_free_travel'],.5*spec0['ring_free_travel']])
    assert model_r>=envelope''')
code=once(code,'program=sha(Path(__file__))','program=sha(Path(__file__)),reader=sha(original)')
if __name__=='__main__':assert __debug__;exec(compile(code,'<registered clearance>','exec'),globals())
