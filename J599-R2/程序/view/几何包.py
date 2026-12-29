"""Serialize CAD meshes and independent deformation fields for the offline viewer.
Indexed triangles are kept in the coordinate frame of the released STEP components.
"""
import json,gzip,base64,math,sys
from pathlib import Path
import numpy as np
from scipy.spatial import Delaunay,cKDTree
from j599 import data,config
root=data.parent;mesh=root/'构建/mesh'
mapping=[];buf=bytearray()
def write(a):
    p=len(buf);buf.extend(a.tobytes());buf.extend(bytes((-len(buf))%4))
    return [p,a.size]
def fields(name,V,sub):
    basis=root/'构建/FEM'/sub
    if not (basis/'field.npz').exists():raise FileNotFoundError(basis)
    q=np.load(basis/'field.npz');init=q['preloaded'if 'populated'in sub else'initial'];disp=q['coords']-init[None];states=json.loads((basis/'curve.json').read_text())
    p=np.column_stack([np.hypot(V[:,0],V[:,1]),(-1 if name[0]=='S' else 1)*V[:,2]])
    uniq,ix=np.unique(np.round(p,5),axis=0,return_inverse=True)
    if 'seal_support'in name:
        # Bonded base keeps its radius beyond a cell. Compute the nearest cell.
        axes=np.array(next(d['xyz']for d in base if d['name']=='P26_lip'))[:,:2]
        rr,idx=cKDTree(axes).query(V[:,:2])
        sel=(rr<1.10)&(V[:,2]<15.0114)
        vec=(V[:,:2]-axes[idx])/np.maximum(1.e-9,rr[:,None])
        loc=np.column_stack([np.minimum(rr,1.20),V[:,2]])
        uniq,ix=np.unique(np.round(loc,4),axis=0,return_inverse=True)
    tree=Delaunay(init);k=tree.find_simplex(uniq)
    nearest=cKDTree(init).query(uniq)[1];t=tree.transform[k]
    b=np.einsum('ijk,ik->ij',t[:,:2,:],uniq-t[:,2])
    b=np.c_[b,1-b.sum(1)]
    W=tree.simplices[k]
    ii=np.rint(np.linspace(0,len(disp)-1,49)).astype(int)
    q2=np.einsum('tijc,ij->tic',disp[ii][:,W],b)
    q2[:,k<0]=disp[ii][:,nearest[k<0]]
    if 'seal_support'in name:
        if len(uniq)>=65535:raise ValueError('overflow')
    info=dict(sub=sub,start=states[0]['D_mm'],end=states[-1]['D_mm'],n=len(ii),d=[states[i]['D_mm']for i in ii],pts=len(uniq),
        ix=write(ix.astype('<u2')),v=write(np.rint(q2*10000.).astype('<i2')))
    if 'seal_support'in name:info.update(direction=write(np.rint(vec*32000).astype('<i2')),active=write(sel.astype('u1')))
    return info
def add(p,aux=False):
    n=p['name'];f=mesh/(n+'.npz')
    a=np.load(f)
    v=a['v'].astype(float);tri=a['f'].astype(int)
    # Position rounding up to half a micrometre per coordinate. Triangle order is the CAD tessellator's order.
    k=1000. if abs(v).max()>=3.20 else 10000.
    assert np.max(abs(v))*k<32767
    xyz=np.rint(v*k).astype('<i2')
    ids=np.diff(tri.reshape(-1),prepend=0).astype('<i4')
    face = n.endswith(('_ink','_type'))
    color = p['color']
    ao=mesh/(n+'.ao.npy')
    light=write(np.load(ao))if ao.exists()else None
    record=dict(name=n,label=p['label'],group=p['group'],paint=color,kind=p['material'],xyz=p['xyz'],aux=aux,art=face,k=k,
                v=write(xyz),f=write(ids),ao=light)
    if n in ('P26_lip','P26_seal_support'):
        record.update(field=fields(n,v,fit),alternate=fields(n,v,op))
    if n in ('P26_lip','P26_seal_support'):record['mask']='AB'
    elif n in ('P26_lip_full','P26_seal_support_full'):record.update(mask='C',field=fields(n,v,full))
    elif n=='P26_pin':record['mask']='C'
    else:record['mask']='BC'if aux else'ABC'
    if n=='S20_gasket':record.update(field=fields(n,v,'ring_log4'))
    mapping.append(record)
def main():
    for d in base:add(d)
    for d in extra+pins:add(d,True)
    for i in ['P26','S20']:
        for end in ['_ink','_type']:
            add(dict(name=i+end,label='孔位丝印' if end=='_ink'else'型号',group='socket'if i=='S20'else('ring'if end=='_type'else'plug'),
                     color='#f2f7de' if end=='_ink' else '#123957',material='ink',xyz=[[0,0,0]]))
    add(dict(name='S20_face_ink',label='对接面孔位编号',group='socket',color='#eeeedd',material='ink',xyz=[[0,0,0]]))
    from 检具数据 import cells,record
    cells(mapping,write,[fit,op,full])
    obj=dict(parts=mapping,config=config,rig=record(write))
    (mesh/'atlas.json').write_text(json.dumps(obj,separators=(',',':'),ensure_ascii=False))
    (mesh/'atlas.bin.gz').write_bytes(gzip.compress(buf,compresslevel=5,mtime=0))
    print('vertices',sum(p['v'][1]//3 for p in mapping),'faces',sum(p['f'][1]//3 for p in mapping),'raw',len(buf),'file',(mesh/'atlas.bin.gz').stat().st_size)
    for p in mapping:
        if p.get('field'):print(p['name'],p['field']['sub'],p['field']['pts'])
if __name__=='__main__':
    fit=sys.argv[1] if len(sys.argv)>1 else 'lip_empty10_n400'
    op=sys.argv[2] if len(sys.argv)>2 else 'lip_socket10_n400'
    full=sys.argv[3] if len(sys.argv)>3 else 'lip_populated10_n400'
    pins=json.loads((data/'备选/插针.json').read_text())
    base=json.loads((data/'parts.json').read_text())
    extra=json.loads((data/'备选/插孔.json').read_text())
    main()
