import bpy,json
from pathlib import Path
p=Path(__file__).resolve().parents[2]
assert Path(bpy.data.filepath).resolve()==(p/'模型/CAD/M3_pair.blend').resolve()
ids=[x for x in bpy.data.objects if x.get('CAD ID')];names=[x['CAD ID']for x in ids]
assert len(ids)==917 and len(set(names))==28 and all(names.count(k)==128 for k in ['P26_pin','P26_lip_full','S20_hood','S20_leaf','S20_sleeve'])
assert all(not q.users_collection[0].hide_render and q.data.polygons and len(q.data.materials)for q in ids)
assert not bpy.data.libraries and not [x for x in bpy.data.images if x.source=='FILE'and x.filepath]
d=dict(blender=bpy.app.version_string,instances=len(names),features=len(set(names)),pin_count=names.count('P26_pin'),
       blade_groups=3,external_file_dependencies=[],scale_m=bpy.context.scene.unit_settings.scale_length)
print(d)
(p/'验证/几何/Blender回读.json').write_text(json.dumps(d,indent=2))
