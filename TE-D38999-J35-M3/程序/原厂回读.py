"""Run identical rays through the recomposed moving nut STEP and compare the original envelope."""
from 几何库 import *
from OCP.BRepIntCurveSurface import BRepIntCurveSurface_Inter
from OCP.gp import gp_Lin,gp_Pnt,gp_Dir
reference=root/'验证/来源/原厂插头径向剖切.json'
s=load('P26_coupling_ring')
rows=[]
for q in json.loads(reference.read_text())['readings']:
    z=q['s_mm']
    if not S['ring_front']<=z<=S['ring_end']:continue
    a=math.radians(180-q['angle_deg'])
    l=gp_Lin(gp_Pnt(0.,0.,z),gp_Dir(math.cos(a),math.sin(a),0.))
    i=BRepIntCurveSurface_Inter();i.Init(s.wrapped,l,1.e-7);x=[]
    while i.More():
        if i.W()>0:x.append(i.W())
        i.Next()
    y=q['radii_mm'][-1]
    rows.append([z,q['angle_deg'],y,max(x),max(x)-y])
e=max(abs(r[-1])for r in rows)
print('rays',len(rows),'max abs mm',e,flush=True)
(root/'验证/几何/STEP轮廓直接对比.json').write_text(json.dumps(dict(n=len(rows),reference='C-YDTS26F25-35PNV001',
      measured='P26_coupling_ring.step',max_mm=e,fields=['s_mm','phi_raw_deg','R_ref_mm','R_model_mm','delta_mm'],records=rows),indent=1))
assert len(rows)==234 and e<.0001
