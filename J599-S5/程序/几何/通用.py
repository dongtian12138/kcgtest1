"""第五版精确几何共用接口。CAD 轴向以插头前沿为零，+s 指向电缆。"""
from pathlib import Path
import sys, json, csv, hashlib
root=Path(__file__).resolve().parents[2]
data=root/'模型'
cad=data/'CAD'
components=cad/'components'
report=root/'验证/几何'
details=report/'零件'
meshdir=root/'构建/mesh'
mechanics=root/'验证/力学'
labels=dict(A='J599 无针空座',B='J599 无针带插孔',C='J599 满针')
sys.path.insert(0,str(data))
def read(path):
    return json.loads(path.read_text(encoding='utf8'))
def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def savecsv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as fp:
        while block:=fp.read(1<<20):h.update(block)
    return h.hexdigest()
spec=read(data/'spec.json')
L,S,M=spec['ratchet'],spec['shell'],spec['material']
U=S['grip']
def family():
    a=read(data/'parts.json')
    extra=read(data/'备选/插孔.json')
    full=read(data/'备选/插针.json')
    assert (len(a),len(extra),len(full))==(25,3,3)
    rows=[]
    for p in a+extra+full:
        tag=p['name']
        mask='BC' if p in extra else 'C' if p in full else 'AB' if tag in ('P26_lip','P26_seal_support') else 'ABC'
        rows.append({**p,'kind':p['material'],'paint':p['color'],'art':False,'mask':mask})
    for code,n in zip('ABC',(441,953,1081)):
        assert sum(p['count']*len(p['xyz'])for p in rows if code in p['mask'])==n
    return rows
def props_path(name):
    folder='备选针' if name=='P26_pin'or name.endswith('_full') else '备选' if name in ('S20_hood','S20_leaf','S20_sleeve') else '几何/零件'
    return root/'验证'/folder/(name+'.json')
