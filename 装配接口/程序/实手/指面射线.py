"""Ray coverage of the actual compiled B4 distal contact meshes.
Use the high-resolution B4 surface, and optionally independent HandKit
tessellations. Never store the latter in the distributable archive.
"""
from 基线指面 import *
from 零件核查 import raster
import csv,zipfile

def get_hulls(m,name):
    for j in range(32):
        g=m.geom(name+'_'+str(j));n=int(g.dataid[0]);k=m.mesh_vertadr[n]
        assert m.body(g.bodyid[0]).name==name
        V=m.mesh_vert[k:k+m.mesh_vertnum[n]].astype(float)
        Q=np.empty(9);mj.mju_quat2Mat(Q,g.quat)
        X=V@Q.reshape(3,3).T+g.pos
        yield X,ConvexHull(X).simplices

def rays(v,t,y,z):
    return np.vstack([raster(v,t,u,z)for u in np.array_split(y,max(1,len(y)//12))])
def compare(r,g):
    same=np.isfinite(r)&np.isfinite(g)
    err=g[same]-r[same];d=abs(err)
    return dict(rays=g.size,on_both=int(same.sum()),missed=int((np.isfinite(r)&~np.isfinite(g)).sum()),
        extra=int((~np.isfinite(r)&np.isfinite(g)).sum()),average_um=float(1000*err.mean()),
        median_um=float(1000*np.median(d)),p95_um=float(1000*np.quantile(d,.95)),maximum_um=float(1000*d.max()))
def kit_files(path):
    origin=path/'原始资料/KCG_HandKit_Ubuntu2404.zip';ref=read(path/'核验/原包.json')
    digest=sha(origin)
    assert ref['原件和副本SHA256']==digest
    pairs={}
    with zipfile.ZipFile(origin)as z:
        for tag,code,file in [('tip','p0062','端部'),('pad','p0059','指垫')]:
            target,=[p for p in z.namelist()if f'/parts/{code}_'in p and p.endswith('.step')]
            with np.load(path/'审查'/(file+'原面.npz'),allow_pickle=False)as a:
                assert str(a['source'])==hashlib.sha256(z.read(target)).hexdigest()
                pairs[tag]=dict(v=a['v'],t=a['t'],step=str(a['source']))
    return pairs
def trial(ref,alt,out,kit=None):
    created=read(alt/'model_provenance.json');details=created['refined_digits']
    assert details['source']==sha(ref/'model_provenance.json') and details['script']==sha(Path(__file__).resolve().parent/'基线指面.py')
    assert details['surface']==sha(alt/'data/surfaces.npz')==sha(ref/'data/surfaces.npz')
    d=read(ref/'model_provenance.json')
    for g in (ref,alt):assert sha(g/'data/grasp.xml')==read(g/'model_provenance.json')['diff']['data/grasp.xml']['output']
    for k in ('physics/contact.hpp','physics/bars.hpp','finish/plant.hpp','data/hand.json','finish/evaluate.py'):
        assert sha(ref/k)==sha(alt/k)
    models=[mj.MjModel.from_xml_path(str(l/'data/grasp.xml'))for l in (ref,alt)]
    full=np.load(alt/'data/surfaces.npz',allow_pickle=False)
    paired=kit_files(kit)if kit else {};target=d['target'];rows=[]
    # Samples avoid tessellation and decomposition boundaries. Subareas
    # keep sharp tip edges and the sides of each rib in the statistics.
    y0=np.linspace(52.013,67.83,141);z0=np.linspace(-9.97,9.97,378)
    y1=np.linspace(5.5,6.997,127);z1=np.linspace(-8.99,8.99,218)
    y2=np.linspace(18.528,51.989,147);z2=np.linspace(-9.95,9.95,172)
    for j,(link,c)in enumerate(details['spec'].items()):
        precise=full['finger_'+link+'_v'].astype(float);faces=full['finger_'+link+'_f']
        opts=[list(get_hulls(m,link))for m in models]
        for region,part,y,z in [('distal','pad',y0,z0),('tip','tip',y1,z1),('proximal','pad',y2,z2)]:
            def local(q):
                if part=='pad':return (q-c['pad_origin'])@c['pad_rotation']
                return q@c['cap_rotation']-c['cap_origin']
            raw=local(precise)
            if part=='tip':
                T=components(precise,faces)[1]
                assert np.ptp(raw[np.unique(T.ravel())],axis=0).max()>17.99
                truth={'B4':rays(raw,T,y,z)}
            else:truth={'B4':rays(raw,faces,y,z)}
            if kit:truth['STEP']=rays(paired[part]['v'],paired[part]['t'],y,z)
            observed=[]
            for solids in opts:
                r=np.full((len(y),len(z)),np.inf)
                for P,F in solids:
                    x=local(P)
                    if x[:,1].max()<y[0]or x[:,1].min()>y[-1]or x[:,2].max()<z[0]or x[:,2].min()>z[-1]:continue
                    r=np.minimum(r,rays(x,F,y,z))
                observed.append(r)
            for name,a in truth.items():
                for layout,b in zip(('original','surface'),observed):
                    rows.append(dict(model=target,finger=j+1,link=link,region=region,reference=name,layout=layout,**compare(a,b)))
            print(target,j+1,region,[(i['reference'],i['layout'],i['missed'],round(i['p95_um'],2),round(i['maximum_um'],2))for i in rows[-2*len(truth):]],flush=True)
    full.close();out.mkdir(exist_ok=True,parents=True)
    f=out/(target+'_射线.csv')
    with f.open('w',encoding='utf-8-sig',newline='')as fp:
        wr=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
    rec=dict(model=target,assembly=sha(alt/'model_provenance.json'),original=details['source'],
        step={k:v['step']for k,v in paired.items()},setup=details,table=sha(f),csv_rows=len(rows))
    (out/(target+'_射线.json')).write_text(json.dumps(rec,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    return rec
if __name__=='__main__':
    if not __debug__:raise SystemExit('checks require enabled assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('original',type=Path);p.add_argument('modified',type=Path);p.add_argument('--kit',type=Path)
    p.add_argument('--out',type=Path,default=base/'验证/平衡/指面分块')
    a=p.parse_args();trial(a.original.resolve(),a.modified.resolve(),a.out,a.kit)
