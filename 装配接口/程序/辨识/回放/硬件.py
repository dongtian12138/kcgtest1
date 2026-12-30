"""Transfer the L arm, hand and environment unchanged. Replace *every*
connector mesh including the shell, contacts, nut, shield and socket."""
from pathlib import Path
import json,sys,os,hashlib,argparse,csv,base64,gzip,shutil,math
import numpy as np
from collections import Counter
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root))
from 接口几何 import Model,meshes,read,sha
def encode(raw):return base64.b64encode(gzip.compress(raw,compresslevel=5,mtime=0)).decode('ascii')
def script(path,variable,doc):
    path.parent.mkdir(exist_ok=True,parents=True)
    s=json.dumps(doc,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    path.write_text('window.'+variable+'='+s+';\n')
def digest(b):return hashlib.sha256(b).hexdigest()
def transfer(L,out):
    old=L/'输出/回放数据';src=old/'硬件.js'
    obj=json.loads(src.read_text().split('=',1)[1].strip().rstrip(';'))
    blob=gzip.decompress(base64.b64decode(obj['geom']))
    assert [k['name']for k in obj['shapes'][21:]]==['core','nut','band','socket']
    used=obj['shapes'][:21];lim=min(k[i]for k in obj['shapes'][21:]for i in ['vo','fo','no']if k[i]>=0)
    def end(g):
        return max(g['vo']+6*g['n'],g['fo']+g['tri']*(6 if g['n']<65536 else 12),g['no']+6*g['n']if g['no']>=0 else 0)
    n=max(end(g)for g in used)
    assert n<=lim and 0<=lim-n<=8
    w=obj['wiring']
    assert w==read(L/'辨识/控制器/data/wiring.json')
    assert len(w['wired_xy_mm'])==w['core_count']==32 and w['cavities']==128
    w['description']='32 simulated lead positions in the L plug attachment frame. No electrical pinout implied.'
    script(out/'硬件.js','K_GEOMETRY',dict(geom=encode(blob[:n]),shapes=used,wiring=w,earth=obj['earth']))
    assert digest(gzip.decompress(base64.b64decode(json.loads((out/'硬件.js').read_text().split('=',1)[1].strip().rstrip(';'))['geom'])))==digest(blob[:n])
    for name in ('轨道.js','THREE_LICENSE.txt'):
        if not (out/name).exists():shutil.copyfile(old/name,out/name)
        assert sha(old/name)==sha(out/name)
    return dict(source=sha(src),arm_hand_bytes=n,arm_hand_sha=digest(blob[:n]),shapes=len(used),discarded=['core','nut','band','socket'],
        removed_bytes=len(blob)-n,arm_hand_file=sha(out/'硬件.js'),orbital_asset=sha(out/'轨道.js'),
        earth=digest(obj['earth'].encode()),lead_origin_sha=sha(L/'辨识/控制器/data/wiring.json'))
def geometry(model,dest):
    item=read(model/'model_provenance.json');z=Model.from_build(item);key=z.variant
    assert z.npairs==item['metal_pairs']
    spec=read(z.model/'parts.json')
    if key!='TE':spec+=read(z.model/'备选/插针.json')+read(z.model/'备选/插孔.json')
    parts={u['name']:u for u in spec}
    group={'P26_coupling_ring','P26_mark','P26_moving','P26_wave','P26_keeper','P26_blades'}
    optics={'P26_shield','P26_shield_ring'}
    always={'P26_coupling_ring','P26_mark','S20_blue','S20_red'}
    inner={'collet','bond','leaf','keeper','blades','moving','wave','insert','seal_support','seal_support_full'}
    layer=[];blob=bytearray()
    faces=Counter();reused={}
    def table(a,dtype):
        blob.extend(bytes((-len(blob))%4));offset=len(blob)
        blob.extend(np.ascontiguousarray(a,dtype=dtype).tobytes());return offset
    local=root/'模型/显示网格'
    idx=read(local/'来源.json')
    for k,v,t in meshes(z.glb):
        if k in reused:
            reused[k]+=1;continue
        reused[k]=1
        part=parts[k];p=np.array(part['xyz'],float)
        which=24 if k.startswith('S20')else 22 if k in group else 23 if k in optics else 21
        v=v.astype('d')-p[0]
        src='CAD';bound=0.
        if k not in always:
            step=z.model/part['file']
            h=sha(step);lite=local/(h+'.npz')
            if h in idx:
                assert sha(lite)==idx[h]['display']
                with np.load(lite,allow_pickle=False)as text:
                    u=text['v'].astype('d');a=text['f'];bound=float(np.max(abs(np.ptp(u,axis=0)-np.ptp(v,axis=0))))
                    assert bound<.14
                    if len(a)<=len(t):v,t=u,a;src='STEP display'
        if which!=24:
            v*=np.array([-1.,1.,-1.]);p*=np.array([-1.,1.,-1.])
            if which==22:v[:,2]-=z.half
        typ='<u2'if len(v)<65536 else'<u4'
        lo=v.min(0);scale=np.maximum(np.ptp(v,axis=0)/65535.,1.e-13)
        enc=np.rint((v-lo)/scale).astype('<u2')
        assert np.max(abs(enc*scale+lo-v))<.001 and t.max()<len(v)
        faces[which]+=len(t)*len(p)
        f=t.ravel().astype(typ);delt=np.diff(f,prepend=f[:1]*0).astype(typ)
        assert np.array_equal(np.cumsum(delt,dtype=typ),f)
        layer.append(dict(name=k,parent=which,color=part['color'],material=part['material'],lo=lo.tolist(),ds=scale.tolist(),
               n=len(v),tri=len(t),vo=table(enc,'<u2'),fo=table(delt,typ),instances=p.tolist(),source=src,interior=k[4:]in inner,
               extent_dev_mm=bound))
    assert all(len(p['instances'])==reused[p['name']]for p in layer)
    assert reused.get('P26_pin',0)==z.npairs and reused.get('S20_hood',0)==(0 if key=='A'else 128)
    w=read(model/'data/wiring.json')
    with (z.model/'contacts.csv').open(encoding='utf-8-sig')as h:contacts=list(csv.DictReader(h))
    xy=np.array([[float(p['pin_face_x_mm']),float(p['pin_face_y_mm'])]for p in contacts])
    D=np.linalg.norm(xy[:,None,:]-np.asarray(w['rear_face_xy_mm'])[None,:,:],axis=-1)
    assert len(set(D.argmin(0)))==128 and D.min(0).max()<1.e-6
    actual=np.array(w['index'])-1
    assert (np.asarray(w['rear_face_xy_mm'])[actual]==w['wired_xy_mm']).all()
    mapping=[int(contacts[j]['id'])for j in D.argmin(0)[actual]]
    # CELLS are positions. A/B have no pin load; a carried no-pin variant
    # represents only an equivalent fixture load and is labelled in the UI.
    label=dict(A='J599 · 插头无针 / 插座空孔',B='J599 · 插头无针 / 插座装孔',C='J599 · S3 满针',TE='TE D38999 · M3.1 满针')[key]
    conf=dict(variant=key,parts=layer,glb=sha(z.glb),geometry=encode(blob),definition=sha(model/'model_provenance.json'),
       label=label,lead_depth=item['mount_geometry']['visual_dielectric_mm'],clamp_depth=z.S['plug_length'],wiring=mapping)
    path=dest/('接头-'+key+'.js');script(path,'J35_PARTS',conf)
    print(key,faces,len(blob),len(layer),len(mapping),'wires',flush=True)
    return dict(variant=key,new_drawing=sha(z.glb),assembly=conf['definition'],groups=len(layer),instances=reused,triangle_count=dict(faces),
        wire_positions=mapping,wire_position_max_error_mm=float(D.min(0)[actual].max()),lead_plane_mm=conf['lead_depth'],
        mount_mm=conf['clamp_depth'],file=sha(path))
if __name__=='__main__':
    if not __debug__:raise SystemExit('do not disable checks')
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('project','builds','dest'):p.add_argument(n,type=Path)
    p.add_argument('--evidence',type=Path)
    p.add_argument('--variants',nargs='+',choices=['C','TE','A','B'],default=['C','TE','A','B'])
    s=p.parse_args();out=s.dest/'回放数据';out.mkdir(parents=True,exist_ok=True)
    res=transfer(s.project.resolve(),out)
    res['connectors']=[geometry(s.builds/k/'模型',out)for k in ('C','TE','A','B')if k in s.variants]
    res['script']=sha(Path(__file__))
    if s.evidence:s.evidence.write_text(json.dumps(res,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
