"""Assemble display mesh atlas from the same STEP tessellations. No remote fetches."""
import numpy as np, json, math, gzip,base64,sys
import trimesh
import shapely
from pathlib import Path
from scipy.spatial import cKDTree
from shapely.ops import polygonize
from j599 import config,data
from j599.facets import read_pair
home=data.parent;source=home/'构建/mesh'
buf=bytearray()
def put(a):
    loc=[len(buf),int(a.size)]
    buf.extend(a.tobytes());buf.extend(bytes((-len(buf))%4))
    return loc
def cap(v,f):
    # Cut an epsilon above the symmetry plane to avoid degenerate coincident edges.
    m=trimesh.Trimesh(v,f,process=False)
    L=trimesh.intersections.mesh_plane(m,plane_normal=[0.,1.,0.],plane_origin=[0.,.00137,0.])[:,:,[0,2]]
    if not len(L):return []
    q=L.reshape(-1,2);pairs=cKDTree(q).query_pairs(.00012,output_type='ndarray')
    a=np.arange(len(q))
    for i,j in pairs:
        if a[i]!=a[j]:a[a==a[j]]=a[i]
    e=a.reshape(-1,2)
    segs=q[e[e[:,0]!=e[:,1]]]
    poly=list(polygonize(shapely.union_all(shapely.linestrings(segs))))
    keep=[];x1,z1=segs[:,0].T;x2,z2=segs[:,1].T
    for p in poly:
        x,z=p.representative_point().coords[0];mask=(z1>z)!=(z2>z)
        inside=np.count_nonzero(x1[mask]+(x2[mask]-x1[mask])*(z-z1[mask])/(z2[mask]-z1[mask])>x)%2
        if inside and p.area>1.e-7:
            tris=shapely.constrained_delaunay_triangles(p.simplify(.00049))
            for t in tris.geoms:
                if t.area>1.e-10:keep.extend(t.exterior.coords[:3])
    return keep
def lathe(rz,seg=48):
    t=np.linspace(0,np.pi*2,seg,endpoint=False)
    v=np.array([[r*np.cos(a),r*np.sin(a),z] for r,z in rz for a in t])
    f=[]
    for j in range(len(rz)):
        for i in range(seg):
            a=j*seg+i;b=j*seg+(i+1)%seg
            c=(b+seg)%len(v);d=(a+seg)%len(v)
            f.extend([[a,b,c],[a,c,d]])
    m=trimesh.Trimesh(v,f,process=False)
    if m.volume<0:f=np.array(f)[:,::-1]
    return v,np.array(f)
def pack():
    metas=[];qc=[]
    def part(name,group,color,xyz,v,f,mat,title):
        c=cap(v,f)
        # Display mesh quantization <=0.25 micrometres for small components, 0.5 otherwise
        k=10000. if np.abs(v).max()<3.2 else 1000.
        assert np.max(abs(v))*k<32767
        raw=np.rint(v*k).astype('<i2')
        idx=np.diff(f.ravel(),prepend=0).astype('<i4')
        xpos=put(raw);tri=put(idx);cross=put(np.array(c,dtype='<f4'))
        ao=source/(name+'.ao.npy')
        lightmap=put(np.load(ao)) if ao.exists() else None
        metas.append(dict(n=name,ao=lightmap,g=group,c=color,i=xyz,v=xpos,f=tri,x=cross,k=k,m=mat,s=title))
        qc.append([name,len(v),len(f),len(c)//3])
    for p in json.loads((data/'parts.json').read_text()):
        key=p['name'];lite=(source/('lite_'+key+'.npz')).exists()
        if not lite or key in ('P26_lip','P26_pin','S20_hood','S20_sleeve','S20_leaf'):
            a=np.load(source/(key+'.npz'))
            part(key,p['group'] if not lite else 'full_cell',p['color'],p['xyz'] if not lite else [[0,0,0]],a['v'],a['f'],p['material'],p['label'])
        if lite:
            a=np.load(source/('lite_'+key+'.npz'))
            part('lite_'+key,p['group'],p['color'],p['xyz'],a['v'],a['f'],p['material'],p['label'])
    for A,(v,f) in enumerate(read_pair(data/'表面/threads_0.50.bin')):
        for j,(u,t) in enumerate(zip(np.split(v,3),np.split(f,3))):
            part(('BB' if A==0 else 'DD')+str(j+1),'contact', ['#168f94','#c7752e','#596fc7'][j],[[0,0,0]],u,t-len(u)*j,'alloy','第%d头牙'%(j+1))
    # Independent gauge plate only to display one cavity at native scale.
    b=config['contact'];f=b['socket_face'];land=b['land'];r=b['bore_d']/2;re=b['entry_d']/2
    v,q=lathe([(1.125,-f),(re,-f),(re,-f-land),(r,-f-land-re+r),(r,-b['cup_entry']),(1.125,-b['cup_entry'])])
    part('Cell_funnel','cell','#729c9a',[[0,0,0]],v,q,'insulator','孔侧入口')
    v,q=lathe([(1.125,-b['cup_entry']),(.79,-b['cup_entry']),(.79,-6.75),(1.125,-6.75)])
    part('Cell_seat','cell','#a8b7b3',[[0,0,0]],v,q,'insulator','绝缘座')
    v,q=lathe([(.9075,b['pin_support']),(.721,b['lip_c']),(1.125,b['lip_c']),(1.125,b['pin_support'])])
    part('Cell_mat','cell','#369987',[[0,0,0]],v,q,'seal','密封锥腔')
    # Pack and preserve the uncompressed metadata for other viewers.
    (source/'atlas.json').write_text(json.dumps(metas,separators=(',',':'),ensure_ascii=False))
    (source/'atlas.bin.gz').write_bytes(gzip.compress(buf,compresslevel=6,mtime=0))
    (source/'cap.json').write_text(json.dumps(qc,indent=2))
    print('caps',[(n,c) for n,j,k,c in qc],'bytes',len(buf),(source/'atlas.bin.gz').stat().st_size)
if __name__=='__main__':pack()

