"""Trace the release meshes, read TE reference datums and audit archived contact configurations.
This script reads an existing installation and produces numerical checks only.
"""
import hashlib,math,sys,csv,json
from pathlib import Path
import numpy as np
home=Path(__file__).resolve().parents[1];dest=home/'验证/旧装配';dest.mkdir(exist_ok=True,parents=True)
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def j(p):return json.loads(p.read_text())
def cad(src):
    import cadquery as cq
    ref=src/'CAD/01_TE_Reference.step'
    s=cq.importers.importStep(str(ref)).solids().vals()
    assert len(s)==1
    p=s[0];box=p.BoundingBox();planes=[]
    for face in p.Faces():
        b=face.BoundingBox()
        if face.geomType()!='PLANE'or b.zlen>1.e-5 or abs(face.normalAt().z-1)>1.e-6 or face.Area()<12:continue
        planes.append(dict(z_mm=(b.zmin+b.zmax)*.5,area_mm2=face.Area(),outside_mm=b.xlen))
    rim=min(planes,key=lambda x:abs(x['z_mm'])+abs(x['outside_mm']-35.6743))
    seat=min(planes,key=lambda x:abs(x['z_mm']+15.)+abs(x['outside_mm']-39.9288))
    length=abs(rim['z_mm']-seat['z_mm'])
    assert abs(length-15.0114)<1.e-4
    q=dict(ref='TE C-YDTS26F25-35PNV001',source_sha256=sha(ref),face_count=len(p.Faces()),solids=1,
           front=rim,shoulder=seat,delta_mm=length,axial_length_mm=box.zlen,all_large_forward_planes=planes)
    (dest/'TE参考件回读.json').write_text(json.dumps(q,indent=2));print(q['ref'],q['front'],q['shoulder'],q['delta_mm'])
def trace(root,src):
    L=root/'L双环境_三指载荷估计与主动卸力';baseline=root/'基线4_TE_M2_7680八例'
    folders=[src/'model',baseline/'assembly',L/'L',L/'定稿/控制器',L/'终判/控制器']
    files=['finish/socket.bin','finish/surface.hpp','finish/insert_load.hpp','finish/points.hpp','physics/coupling.hpp','finish/plant.hpp','finish/evaluate.py']
    plots=[]
    for name,f in zip(['release','baseline4_m2','L','L_initial_final','L_later_check'],folders):
        hashes={k:sha(f/k)for k in files if(f/k).is_file()}
        plots.append(dict(label=name,SHA256=hashes))
        assert 'rows of 48' in (f/'physics/coupling.hpp').read_text()
        if name!='release':
            assert '+14.60499966' in (f/'finish/plant.hpp').read_text()
            assert 'min_pins==128'in (f/'finish/evaluate.py').read_text().replace(' ','')
    for k in ['finish/socket.bin','finish/surface.hpp','finish/insert_load.hpp']:
        assert len(set(p['SHA256'][k]for p in plots))==1
    model=plots[0]['SHA256']['finish/socket.bin']
    rec=[]
    for code,d in [('B4',baseline/'运行'),('L_定稿',L/'定稿/运行/地面/原条件'),('L_终判',L/'终判/运行/地面/原条件')]:
        for p in sorted(d.iterdir()):
            path=p/'finish/request.json'
            if not path.exists():continue
            z=j(path)
            rec.append(dict(run=code,case=p.name,sha256=z['model'],mask=z['insert'],same_mesh=z['model']==model))
    for label in ['B4','L_定稿','L_终判']:
        a=[r for r in rec if r['run']==label]
        print(label,len(a),sum(x['same_mesh']and x['mask']==15 for x in a),flush=True)
    assert len([r for r in rec if r['run']=='B4'])==8 and all(x['same_mesh']and x['mask']==15 for x in rec)
    w=np.load(src/'model/data/working_surfaces.npz')
    info=[]
    for name in ('core','socket'):
        v=w[name+'v'];f=w[name+'f'];t=v[f];r=np.linalg.norm(t[:,:,:2],axis=2)
        z=t[:,:,2].mean(1)
        h=(np.ptp(t[:,:,2],axis=1)<1.e-5)&(z<-14.3)&(z>-15.3)&(r.max(1)>17.2)
        info.append(dict(part=name,plane=float(np.median(z[h])),inner_vertices_mm=float(r[h].min()),outer_vertices_mm=float(r[h].max()),triangles=int(h.sum())))
    dims=j(dest/'TE参考件回读.json')
    tab=dict(names=j(src/'model/data/source.json')['interface'],tracked=plots,positions=info,M2_stop_mm=14.60499966,
             shoulder_difference_mm=dims['delta_mm']-14.60499966,requests=rec)
    (dest/'M2代码与运行来源.json').write_text(json.dumps(tab,ensure_ascii=False,indent=2))
    print(info,tab['shoulder_difference_mm'])
if __name__=='__main__':
    root=Path(sys.argv[1]);src=root/'连接器模型发布/分支/TE-D38999-J35-M2'
    if 'cad'in sys.argv:cad(src)
    else:trace(root,src)
