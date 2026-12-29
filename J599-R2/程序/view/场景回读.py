"""Run with the distributed .blend in a background Blender process."""
import bpy,json
from pathlib import Path
r=Path(__file__).resolve().parents[2]
p=r/'模型/CAD/J599_R2.blend'
assert Path(bpy.data.filepath).resolve()==p.resolve()
objects=[o for o in bpy.data.objects if o.get('CAD ID')]
ids=[o['CAD ID']for o in objects]
kit=('S20_sleeve','S20_leaf','S20_hood')
full=('P26_pin','P26_lip_full','P26_seal_support_full')
printed=('P26_ink','S20_ink','S20_face_ink','P26_type','S20_type')
assert all(ids.count(n)==128 for n in (*kit,*full[:2],'P26_lip','P26_collet','S20_collet'))
assert all(ids.count(n)==1 for n in (*printed,'P26_moving','P26_fixed','P26_wave'))
assert all(o.users_collection[0].hide_render==(o['CAD ID'] in kit+full) for o in objects)
assert all(len(o.data.polygons)>0 and len(o.data.materials)>0 for o in objects)
assert len(objects)==1052 and ids.count('P26_pin')==128
assert not bpy.data.libraries and not [x for x in bpy.data.images if x.source=='FILE'and x.filepath]
q={'blender':bpy.app.version_string,'instances_including_ink':len(ids),'optional_disabled':sum(i in kit+full for i in ids),
   'pin_count':ids.count('P26_pin'),'distinct_CAD_or_ink_features':len(set(ids)),
   'external_file_dependencies':[],'scale_m':bpy.context.scene.unit_settings.scale_length}
assert abs(q['scale_m']-.001)<1.e-8
(r/'验证/几何/Blender回读.json').write_text(json.dumps(q,indent=2))
print(q)
