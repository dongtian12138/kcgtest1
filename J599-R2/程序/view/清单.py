"""Static assets have no dependency on a successful dynamics trajectory."""
from pathlib import Path
import json
root=Path(__file__).resolve().parents[2]
model=root/'模型'
read=lambda path:json.loads((model/path).read_text())
rows=[]
for source,flag in [('parts.json','ABC'),('备选/插孔.json','BC'),('备选/插针.json','C')]:
    for p in read(source):
        mask='AB' if p['name']in ('P26_lip','P26_seal_support') else flag
        rows.append(dict(p,paint=p['color'],kind=p['material'],aux=flag!='ABC',art=False,mask=mask))
for i in ['P26','S20']:
    for end in ['_ink','_type']:
        rows.append(dict(name=i+end,label='孔位丝印' if end=='_ink'else'型号',group='socket'if i=='S20'else('ring'if end=='_type'else'plug'),
             paint='#f2f7de' if end=='_ink' else '#123957',kind='ink',xyz=[[0,0,0]],aux=False,mask='ABC',art=True))
rows.append(dict(name='S20_face_ink',label='对接面孔位编号',group='socket',paint='#eeeedd',kind='ink',xyz=[[0,0,0]],aux=False,mask='ABC',art=True))
def build():
    (root/'构建/mesh/design.json').write_text(json.dumps(dict(parts=rows,config=read('spec.json')),ensure_ascii=False))
if __name__=='__main__':build()
