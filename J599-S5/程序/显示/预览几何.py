"""Offline shell. Retain exact vertex coordinates, triangle indices and instances.
The web display is a derived asset. It never modifies a contact mesh."""
from pathlib import Path
import hashlib,json,math
root=Path(__file__).resolve().parents[2]
def read(f):return json.loads(f.read_text())
def sha(f):
 with f.open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
import gzip,base64,struct
def pack(out):
 te=False; dest=out/'视图';dest.mkdir(exist_ok=True)
 code='J'
 files={'A':'J599 无针空座.glb','B':'J599 无针带插孔.glb','C':'J599 满针.glb'}
 mem=bytearray();items={};source={}
 for k,f in files.items():
    p=out/'总装'/f;source[k]=sha(p)
    with p.open('rb')as h:
        n=struct.unpack('<4s4I',h.read(20))[3];s=json.loads(h.read(n));h.read(8);buf=h.read()
    for i,mesh in enumerate(s['meshes']):
        o=mesh['primitives'][0];name=mesh['name'];attr=o['attributes']
        nodes=[x for x in s['nodes']if x.get('mesh')==i]
        material=s['materials'][o['material']]['name']
        params=dict(id=name,label=nodes[0]['extras']['label'],group=nodes[0]['extras']['group'],material=material,xyz=[[round(1000*v,9)for v in x['translation']]for x in nodes])
        hashes=[];sections=[]
        for j in [attr['POSITION'],attr['NORMAL'],o['indices']]:
            acc=s['accessors'][j];v=s['bufferViews'][acc['bufferView']];a=v.get('byteOffset',0)+acc.get('byteOffset',0)
            q=buf[a:a+v['byteLength']]
            hashes.append(hashlib.sha256(q).hexdigest())
            sections.append((q,acc['componentType']))
        if name in items and items[name]['hash']==hashes and items[name]['xyz']==params['xyz']:
            items[name]['keys'].append(k);continue
        uid=name if name not in items else name+'_'+k
        attrs=[]
        for q,dt in sections:
            mem.extend(b'\0'*(-len(mem)%4));attrs.append([len(mem),len(q),dt]);mem.extend(q)
        items[uid]={**params,'a':attrs,'keys':[k],'hash':hashes}
 spec=read(out/'模型/spec.json')
 big=json.dumps(dict(parts=list(items.values()),spec=spec,te=te,files=files,source=source),ensure_ascii=False,separators=(',',':'))
 compressed=base64.b64encode(gzip.compress(bytes(mem),compresslevel=6,mtime=0)).decode()
 (dest/'几何.js').write_text('window.CAD='+big+';\nwindow.VERTICES="'+compressed+'";\n')
 print(out.name,len(items),len(compressed),flush=True)
if __name__=="__main__":pack(root)
