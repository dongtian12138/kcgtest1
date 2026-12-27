"""Create a FreeCAD document from reusable STEP parts, with one group per subassembly."""
import os,sys,traceback,json
from pathlib import Path
import FreeCAD as App,Part
root=Path(os.environ['J599_MODEL_ROOT'])
data=root/'模型'
datalog=root/'验证/几何'
docfile=data/'CAD'/'J599_pair.FCStd'
def generate():
    manifest=json.loads((data/'parts.json').read_text())
    doc=App.newDocument('J599_25_35_N')
    doc.Label='J599  /  25-35 N  ·  结构参考'
    groups={}
    for name,label in [('socket','01   /20FJ35SN 插座'),('plug','02   /26FJ35PN 插头'),('ring','03   连接环与防松件')]:
        o=doc.addObject('App::Part',name);o.Label=label;groups[name]=o
        if name!='socket':o.Placement=App.Placement(App.Vector(0,0,18),App.Rotation())
        o.addProperty('App::PropertyString','Reference','J599').Reference='座口为零，插头与连接环预览间隔 18 mm，位移方向沿 Z 轴'
    total=0;info=[]
    for rec in manifest:
        base=Part.read(str(data/rec['file']))
        assert not base.isNull() and base.isValid() and len(base.Solids)==rec['count'],rec['name']
        count=len(rec['xyz'])
        if count>1:
            inserted=[]
            for loc in rec['xyz']:
                obj=base.copy(False,False)
                obj.translate(App.Vector(*loc))
                inserted.append(obj)
            shape=Part.makeCompound(inserted)
        else:shape=base
        name=rec['name'];item=doc.addObject('Part::Feature',name)
        item.Label=rec['label']+('  ×  '+str(count) if count>1 else '')
        groups[rec['group']].addObject(item)
        item.Shape=shape
        item.addProperty('App::PropertyString','ModelCode','J599').ModelCode=name
        item.addProperty('App::PropertyString','Stock','J599').Stock=rec['material']
        item.addProperty('App::PropertyString','ReferenceColour','J599').ReferenceColour=rec['color']
        info.append([name,len(shape.Solids)]);total+=len(shape.Solids)
    doc.recompute();tmp=root/'构建'/'J599_current.FCStd'
    doc.saveAs(str(tmp));App.closeDocument(doc.Name)
    check=App.openDocument(str(tmp))
    obs=[o for o in check.Objects if hasattr(o,'ModelCode')]
    back=0
    for o in obs:
        assert o.Shape.isValid() and not o.Shape.isNull(),o.Label
        back+=len(o.Shape.Solids)
    assert total==back and len(obs)==len(manifest)
    App.closeDocument(check.Name)
    tmp.replace(docfile)
    (datalog/'FreeCAD回读.json').write_text(json.dumps({'version':App.Version()[:3],'parts':len(obs),'components':info,'solids':back,'valid':True},indent=2,ensure_ascii=False))
try:generate()
except Exception:
    (root/'记录/FreeCAD错误.txt').write_text(traceback.format_exc())
    raise

