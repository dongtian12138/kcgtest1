"""Read all solids of each final STEP assembly back from disk.
Compare their volume, centroid and central tensor to re-read part files,
then compute rigid-group mass properties using only the assigned densities.
Use a separate Python with CadQuery, OCP and numpy.
"""
from pathlib import Path
import cadquery as cq
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
import numpy as np
from collections import Counter
import argparse,math,hashlib,json,csv,gc
root=Path(__file__).resolve().parents[1]
def read(f):return json.loads(f.read_text())
def sha(f):
    with f.open('rb')as s:return hashlib.file_digest(s,'sha256').hexdigest()
def props(s):
    q=GProp_GProps()
    acc=BRepGProp.VolumeProperties_s(s.wrapped,q,1.e-9,True,False)
    x=q.CentreOfMass();M=q.MatrixOfInertia()
    v=q.Mass()
    assert v>0 and math.isfinite(v)
    A=np.array([[M.Value(i+1,j+1)for j in range(3)]for i in range(3)])
    return v,np.array([x.X(),x.Y(),x.Z()]),A,acc
def add(items):
    m=sum(x[0]for x in items)
    c=sum(q*r for q,r,J in items)/m
    I=sum(J+q*(np.eye(3)*((r-c)@(r-c))-np.outer(r-c,r-c)) for q,r,J in items)
    return m,c,I
def test(v,dest,cached):
    M=root.parent/('TE-D38999-J35-M3'if v=='TE'else'J599-S3')/'模型';spec=read(M/'spec.json')
    asm=M/'CAD'/dict(A='J599_pair.step',B='J599_pair_socket_metal.step',C='J599_pair_full.step',TE='M3_pair.step')[v]
    parts=read(M/'parts.json')
    if v!='TE':
        if v in ('B','C'):parts+=read(M/'备选/插孔.json')
        if v=='C':
            install=read(M/'备选/插针.json')
            free=[k for k in parts if k['name']in ('P26_seal_support','P26_lip')]
            parts=[k for k in parts if k not in free]+install
    a=cq.importers.importStep(str(asm)).val();solids=a.Solids();n=len(solids)
    print(v,n,'parts',len(parts),'reading assembly',flush=True)
    actual=[props(s)for s in solids]
    vol=np.array([f[0]for f in actual]);centres=np.array([f[1]for f in actual])
    used=np.zeros(n,bool);check=[];items=[]
    for e in parts:
        name=e['name'];f=M/e['file'];dig=sha(f)
        if dig not in cached:
            part=cq.importers.importStep(str(f)).val()
            cached[dig]=[props(s)for s in part.Solids()]
        exp=cached[dig]
        assert len(exp)==e['count'],(name,len(exp),e['count'])
        group=e['group']
        if group in ('wave','drive'):group='ring'
        offset=np.array([0,0,18. if group!='socket'else 0.])
        for pos,nxyz in enumerate(e['xyz']):
            for ix,(V,p,A,err) in enumerate(exp):
                b=p+nxyz+offset
                gap=np.linalg.norm(centres-b,axis=1);rel=abs(vol/V-1.)
                scan=np.where(used,np.inf,gap+rel)
                j=int(scan.argmin())
                assert not used[j]
                used[j]=True
                m,c,I,acc=actual[j]
                check.append(dict(solid=j,name=name,instance=pos,inside_part=ix,group=group,file_sha256=dig,volume_mm3=m,delta_volume_relative=rel[j],
                        COM_error_mm=gap[j],tensor_relative=np.linalg.norm(A-I)/np.linalg.norm(I),integration_estimate=acc))
                items.append((name,group,e['material'],m,c-offset,I))
    assert np.all(used) and n==len(check)
    correction=1.
    if v=='C':
        original=0.
        for k in free:
            key=sha(M/k['file'])
            if key not in cached:cached[key]=[props(s)for s in cq.importers.importStep(str(M/k['file'])).val().Solids()]
            original+=sum(r[0]for r in cached[key])*len(k['xyz'])
        correction=original/sum(m for name,g,r,m,c,I in items if name in ('P26_lip_full','P26_seal_support_full'))
    ref=read(M/'mass.json')['cad'];groups={}
    for g,key in [('plug','plug_full'if v=='C'else'plug'),('ring','ring'if v=='TE'else'rotating'),('socket','socket_with_optional_metal'if v in ('B','C')else'socket')]:
        selected=[]
        for name,group,material,vol0,q,A in items:
            if group!=g:continue
            rho=spec['material'][material+'_density_g_cm3']*.001
            if name in ('P26_lip_full','P26_seal_support_full'):rho*=correction
            selected.append((rho*vol0,q,A*rho*.001))
        # A scaled to kg mm² first, displacement term in same units.
        m,c,I=add([(a*.001,b,A)for a,b,A in selected])
        b=ref[key];B=np.array(b['I_com_kg_mm2'])
        groups[g]=dict(solids=len(selected),mass_g=m*1000,reference_g=b['mass_g'],delta_g=m*1000-b['mass_g'],center_mm=c.tolist(),
                        center_error_mm=float(np.linalg.norm(c-b['com_mm'])),I_kg_mm2=I.tolist(),I_relative=float(np.linalg.norm(I-B)/np.linalg.norm(B)))
    align={k:float(max(f[k]for f in check))for k in ('COM_error_mm','delta_volume_relative','tensor_relative','integration_estimate')}
    doc=dict(variant=v,step=sha(asm),CAD=sha(M/'mass.json'),spec=sha(M/'spec.json'),solids=n,matched=int(used.sum()),maxima=align,group=groups,
        seal_density_ratio=correction,CadQuery=cq.__version__,incidence=Counter(x[0]for x in items))
    with (dest/(v+'_实体.csv')).open('w',encoding='utf-8-sig',newline='')as fp:
        w=csv.DictWriter(fp,fieldnames=list(check[0]),lineterminator='\n');w.writeheader();w.writerows(check)
    (dest/(v+'_总图.json')).write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(v,n,align,[(k,a['delta_g'],a['I_relative'])for k,a in groups.items()],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('checks require Python without -O')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=['A','B','C','TE'],nargs='+',default=['A','B','C','TE'])
    p.add_argument('--out',type=Path,default=root/'验证/平衡/惯量/STEP')
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);cached={}
    for v in a.model:test(v,a.out,cached);gc.collect()
