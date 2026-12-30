"""Archive auditable shell mesh metadata, compliance matrices and solver checks.
No fitted coefficients are transferred to the simulation or to a controller.
"""
from pathlib import Path
import csv,sys,re,hashlib,json,argparse
import numpy as np
base=Path(__file__).resolve().parent
AD=base.parents[1]; V=AD/'验证/压力/壳体'
parts=['S20_housing','P26_coupling_ring']
levels=('dual','medium','fine')
modes=('remote','guided','backed')
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def emit(p,x):
    if p.suffix=='.csv':
        with p.open('w',encoding='utf-8-sig')as f:
            w=csv.DictWriter(f,fieldnames=list(x[0]),lineterminator='\n');w.writeheader();w.writerows(x)
    else:p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def checkmesh(f,code,k,level,doc):
    spec=AD.parent/('J599-S3'if code=='J599'else'TE-D38999-J35-M3')/'模型/CAD/components'/(k+'.step')
    mesh=np.load(f/level/(k+'.npz'),allow_pickle=False)
    assert bool(mesh.get('te',False))==(code=='TE')
    p=mesh['p'];e=mesh['e'];faces=mesh['f'];q=mesh['quality'];volume=float(mesh['v'])
    assert len(e)==doc['elements']==len(q)and len(p)==doc['nodes'] and np.all(q>0)
    v=p[e];local=np.linalg.det(v[:,1:]-v[:,0:1])/6;assert local.min()>0
    s=p[faces];area=.5*np.cross(s[:,1]-s[:,0],s[:,2]-s[:,0])
    diff=abs(np.sum(area*s.mean(1))/3.-local.sum())
    assert diff<1.e-7
    # Check the complete skin, not only the oriented sum.
    ff=e[:,np.array([[0,1,2],[0,2,3],[0,1,3],[1,2,3]])].reshape(-1,3)
    uniq,n=np.unique(np.sort(ff,1),axis=0,return_counts=True)
    assert max(n)==2 and np.array_equal(uniq[n==1],np.unique(np.sort(faces,1),axis=0))
    assert np.linalg.norm(area.sum(0))<1.e-7
    a=np.array([m[k][0]for m in read(base/'contacts.json')]);bad=q<.01
    distance=None if not np.any(bad)else float(np.linalg.norm(v[bad][:,:,None,:]-a,axis=3).min())
    warn=(f/(k+'-'+level+'.log')).read_text(errors='replace')
    poor=re.search(r'(\d+) ill-shaped tets',warn)
    assert 'Error   :' not in warn and not re.search(r'[1-9]\d* errors',warn)
    return dict(model=code,part=k,level=level,step_sha256=sha(spec),h_mm=mesh['hs'][0],h0_mm=mesh['hs'][1],growth=mesh['hs'][2],
        nodes=len(p),tetrahedra=len(e),boundary_triangles=len(faces),volume_mm3=local.sum(),step_mm3=volume,
        relative_volume=local.sum()/volume-1,volume_from_surface_diff_mm3=diff,min_element_mm3=local.min(),
        Gmsh_ill_shaped_warning=int(poor[1]) if poor else 0,final_min_SICN=float(q.min()),
        final_SICN_below_001=int(bad.sum()),nearest_bad_node_to_load_mm=distance)
def run(work,dest,models):
    dest.mkdir(exist_ok=True,parents=True);proof={};nodes=[];linear=[];check=[];orders=[]
    for code in models:
        store=work/('te'if code=='TE'else'.');allrows={};proof[code]=allrows
        for h in levels:
            folder=store/h
            docs=[read(folder/(k+'.json'))for k in parts]
            allrows[h]=bank={k:v for k,v in zip(parts,docs)}
            for k,d in zip(parts,docs):
                assert d['E_MPa']==68900 and d['nu']==.33 and d['radii_mm']==[.15,.30,.60]
                nodes.append(checkmesh(store,code,k,h,d))
                if h=='dual':
                    v=read(folder/(k+'_ccx.json'));bank[k+'_ccx']=v
                    assert v['mesh']==k and v['warnings']==0 and v['relative_abs']<1.e-4
                    assert v['calculated_mm']==d['results']['guided']['compliance_mm_N'][1][1][1]
                    check.append(dict(model=code,**v))
            for mode in modes:
                matrices=[np.array(d['results'][mode]['compliance_mm_N'])for d in docs]
                for d in docs:
                    s=d['results'][mode]
                    assert s['max_residual_N']<1.e-6 and s['asymmetry_mm_N']<1.e-8
                # Bodies are in series. Normals have already been pulled back into the
                # two CAD frames with opposite signs. Work-conjugate compliance adds.
                for i,H in enumerate(sum(matrices)):
                    assert np.linalg.eigvalsh(H).min()>0
                    linear.append(dict(model=code,level=h,fixture=mode,sigma_mm=docs[0]['radii_mm'][i],
                        H11_mm_N=H[0,0],H12_mm_N=H[0,1],H21_mm_N=H[1,0],H22_mm_N=H[1,1],
                        isolated_oblique_N_mm=1./H[0,0],isolated_radial_N_mm=1./H[1,1]))
                for degree in ([1,2] if mode=='guided'else[2]):
                    projected=[]
                    for k in parts:
                        key=k+'_'+mode+'_p'+str(degree)
                        v=read(folder/(key+'.json'));bank[key]=v
                        assert v['level']==h and v['order']==degree and v['mesh']==k and v['fixture']==mode
                        assert v['unit_N']==1. and v['sigma_mm']==.30 and v['warnings']==0 and v['compliance_mm_N']>0
                        if mode=='guided'and degree==2:
                            assert np.linalg.norm(np.array(v['centroid_mm'])-bank[k+'_guided_p1']['centroid_mm'])<1.e-8
                        projected.append(v)
                    orders.append(dict(model=code,level=h,fixture=mode,element='C3D4'if degree==1 else'C3D10',
                      sigma_mm=.30,nodes=sum(x['nodes']for x in projected),loaded_nodes=sum(x['cload_n']for x in projected),
                      socket_mm_N=projected[0]['compliance_mm_N'],ring_mm_N=projected[1]['compliance_mm_N'],
                      pair_N_mm=1./sum(x['compliance_mm_N']for x in projected)))
    for code in models:
        print(code)
        for mode in modes:
            values=[x['pair_N_mm']for x in orders if x['model']==code and x['fixture']==mode and x['element']=='C3D10']
            print(mode,np.round(values,2),'fine/medium - 1',round(values[2]/values[1]-1,5),flush=True)
    emit(dest/'原始柔度.json',proof);emit(dest/'实体和网格.csv',nodes);emit(dest/'线性单元矩阵.csv',linear)
    emit(dest/'双求解器.csv',check);emit(dest/'单元和支撑.csv',orders)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scratch',type=Path)
    p.add_argument('--out',type=Path,default=V);p.add_argument('--model',nargs='+',choices=['J599','TE'],default=['J599','TE'])
    a=p.parse_args();run(a.scratch,a.out,a.model)
