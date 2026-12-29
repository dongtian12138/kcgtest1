"""Standalone FCStd with separate groups. No external Python objects required to open."""
from pathlib import Path
import traceback,os,sys,json
import FreeCAD as App,Part
root=Path(os.environ['M3_MODEL_ROOT'])
data=root/'模型'
suffix=''
dest=data/'CAD'/'M3_pair.FCStd'
classes={'socket':'01   插座   D38999/20FJ35SN','plug':'02   插头本体   D38999/26FJ35PN','ring':'03   连接螺套与止退双片簧'}
def generate():
    rows=json.loads((data/'parts.json').read_text())
    doc=App.newDocument('TE_D38999_J35_M3')
    doc.Label='D38999  ·  25-35 N  |  M3  ·  128 对触点'
    groups={}
    for code,title in classes.items():
        g=doc.addObject('App::Part',code);g.Label=title
        g.addProperty('App::PropertyString','Datum','M3').Datum='插座口为零。正 Z 指向插头尾部。打开时两壳端面间隔 18 mm。'
        g.addProperty('App::PropertyString','Scope','M3').Scope='128 对触点。外壳按工程参考件。止退结构取自 DEUTSCH 专利图例，具体尺寸、预压和齿数未获厂方确认。'
        if code!='socket':g.Placement=App.Placement(App.Vector(0,0,18),App.Rotation())
        groups[code]=g
    for p in rows:
        name=p['name'];base=Part.read(str(data/p['file']))
        assert base.isValid() and len(base.Solids)==p['count'],name
        xyz=p['xyz']
        if len(xyz)>1:
            items=[]
            for v in xyz:
                obj=base.copy(False,False)
                obj.translate(App.Vector(*v))
                items.append(obj)
            shape=Part.makeCompound(items)
        else:shape=base
        obj=doc.addObject('Part::Feature',name);groups[p['group']].addObject(obj)
        obj.Label=p['label']+(f"  ×  {len(xyz)}" if len(xyz)>1 else '')
        obj.Shape=shape
        obj.addProperty('App::PropertyString','ModelCode','M3').ModelCode=name
        obj.addProperty('App::PropertyString','MaterialID','M3').MaterialID=p['material']
        obj.addProperty('App::PropertyString','ReferenceColour','M3').ReferenceColour=p['color']
        obj.addProperty('App::PropertyInteger','Instances','M3').Instances=len(xyz)
        if App.GuiUp:obj.ViewObject.ShapeColor=tuple(int(p['color'][x:x+2],16)/255. for x in (1,3,5))
    doc.recompute();tmp=root/'构建'/('FCVerify'+suffix+'.FCStd')
    doc.saveAs(str(tmp));App.closeDocument(doc.Name)
    doc=App.openDocument(str(tmp));checks=[]
    for obj in doc.Objects:
        if not hasattr(obj,'ModelCode'):continue
        assert not obj.Shape.isNull() and obj.Shape.isValid()
        n=obj.ModelCode
        parent=next(g for g in doc.Objects if g.TypeId=='App::Part' and obj in g.Group)
        z=parent.Placement.multiply(obj.Placement).Base.z
        expected=next(p for p in rows if p['name']==n)
        assert abs(z-(18 if n.startswith('P26') else 0))<1.e-7
        assert len(obj.Shape.Solids)==len(expected['xyz'])*expected['count']
        checks.append([n,len(obj.Shape.Solids),z])
    assert len(checks)==len(rows)
    App.closeDocument(doc.Name)
    tmp.replace(dest)
    (root/'验证/几何'/('FreeCAD回读'+suffix+'.json')).write_text(json.dumps(dict(version=App.Version()[:3],valid=True,features=len(checks),solids=sum(x[1] for x in checks),parts=checks),indent=2))
try:generate()
except Exception:
    (root/'构建/FC_error.log').write_text(traceback.format_exc())
    raise
