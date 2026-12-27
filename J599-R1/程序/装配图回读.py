"""Headless verification of placements and the exported pin and socket centrelines."""
import FreeCAD as App,Part,os,math,traceback,csv,json
from pathlib import Path
home=Path(os.environ['J599_MODEL_ROOT'])
data=home/'模型'
def check():
    targets=[(float(r['socket_x_mm']),float(r['socket_y_mm'])) for r in csv.DictReader((data/'contacts.csv').open())]
    def radial(centres):
        assert len(centres)==128,len(centres)
        d=[];seen=set()
        for a in centres:
            e,idx=min((math.dist(a,x),i)for i,x in enumerate(targets));seen.add(idx);d.append(e)
        assert len(seen)==128
        return max(d)
    def mid(b):return [.5*(b.XMin+b.XMax),.5*(b.YMin+b.YMax)]
    def axes(solids,z):
        centres=[]
        for s in solids:
            b=s.optimalBoundingBox(False)
            assert abs(b.ZMin-z)<1.e-5,(z,b.ZMin)
            centres.append(mid(b))
        return radial(centres)
    doc=App.openDocument(str(data/'CAD/J599_pair.FCStd'))
    props={}
    for p in doc.Objects:
        if not hasattr(p,'ModelCode'):continue
        tr=p.getGlobalPlacement()
        model=p.ModelCode
        assert abs(tr.Base.z-(18. if model.startswith('P26') else 0.))<1.e-7,(model,tr.Base)
        if model in ('P26_pin','S20_hood'):
            props['FCStd_'+model+'_error_mm']=axes(p.Shape.Solids,9.4615 if model=='P26_pin' else -6.93)
    App.closeDocument(doc.Name)
    # Read the pair's actual STEP topology with FreeCAD, without using labels or the authoring library.
    scene=Part.read(str(data/'CAD/J599_pair.step'));pin=[];hood=[];n=0
    zlo=1e10;zhi=-1e10;pos=1e10;neg=-1e10
    for ss in scene.Solids:
        b=ss.optimalBoundingBox(False);n+=1
        zlo=min(zlo,b.ZMin);zhi=max(zhi,b.ZMax)
        if b.ZMax<1.:neg=max(neg,b.ZMax)
        if b.ZMin>1.:pos=min(pos,b.ZMin)
        if abs(b.ZMin-27.4615)<1e-5 and abs(b.ZLength-13.4874)<1.e-5:pin.append(mid(b))
        if abs(b.ZMin+6.93)<1.e-5 and abs(b.ZMax+1.37)<1.e-5:hood.append(mid(b))
    props.update(number=n,min_z=zlo,max_z=zhi,front_separation_mm=pos-neg,STEP_pin_error_mm=radial(pin),STEP_hood_error_mm=radial(hood))
    assert n==1346 and abs(pos-neg-18.)<1.e-4 and abs(zlo+31.45)<1.e-5 and abs(zhi-48.95)<1.e-5
    assert max(v for k,v in props.items() if 'error' in k)<1.e-5
    (home/'验证/几何/导出位置.json').write_text(json.dumps(props,indent=2))
try:check()
except Exception:
    (home/'记录/位置诊断.txt').write_text(traceback.format_exc())
    raise

