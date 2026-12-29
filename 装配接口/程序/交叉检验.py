"""Check the compiled three-dimensional transfer, including holding out non-grid poses.
The coaxial boundary is a data-transfer test. The interior comparison is to
a denser elastic solve away from training and interpolation stations.
"""
from pathlib import Path
import sys,os,json,numpy as np,csv
from 物理回读 import compile_query,home,read,sha
sys.path.insert(0,str(home.parent/'J599-R2/模型'))
from j599.pair import cell
def stats(v):
    return dict(median=np.median(v,axis=0).tolist(),p95=np.percentile(v,95,axis=0).tolist(),
                p99=np.percentile(v,99,axis=0).tolist(),max=v.max(axis=0).tolist())
def check(asset):
    m=read(asset/'model_provenance.json')
    assert m['metal_pairs']==128
    tag=m['target']
    assert m['law']['terminal_sha256']==sha(home/'模型/双槽22D.npz')
    lib,err,query=compile_query(asset)
    rng=np.random.default_rng(20261230)
    d=np.r_[rng.uniform(11.6,12.23,256),rng.uniform(12.23,15.,256)]
    D=np.tile(d,3)
    R=np.concatenate([rng.uniform(l,h,len(d))for l,h in [(0.,.020),(.020,.040),(.040,.065)]])
    theta=rng.uniform(0.,2*np.pi,len(R))
    X,Y=R*np.cos(theta),R*np.sin(theta)
    p=np.c_[D,np.zeros((len(D),3)),X,Y]
    v=query(p)
    assert np.max(v[:,24:])==0
    ref=[];diff=[]
    for j,(depth,x,y)in enumerate(zip(D,X,Y)):
        f=cell(depth,(x,y),ndiv=3,port=True,tangent_mm=.0009 if depth<12.26 else .002)
        ff=f['port']
        ref.append([*f['lateral_N'],ff[:,2].sum(),f['leaf_sum_N'],f['bore_N']+f['hood_N']+f['post_N']])
        if j%61==0:
            a,b=[cell(depth+h,(x,y),ndiv=3,port=True)for h in (-1.e-6,1.e-6)]
            g=cell(depth,(x,y),ndiv=3,port=True)
            diff.append((b['energy_Nmm']-a['energy_Nmm'])/2.e-6-g['port'][:,2].sum())
        if j%200==0:print('solve',tag,j,len(R),flush=True)
    ref=np.array(ref)
    estimate=np.c_[-v[:,5]-v[:,10],-v[:,6]-v[:,11],v[:,7]+v[:,12],v[:,14],v[:,9]]/128
    delta=abs(ref-estimate)
    names='Fx,Fy,axial,clip_radial,wall_radial'.split(',')
    summary=dict(model=tag,sha256=m['law']['sha256_table']if 'sha256_table'in m['law']else m['law']['sha256'],
          columns=names,units='N per populated pair',n=len(ref),held_out='non-grid, nominally parallel, no finger feedback',
          work_difference_N=stats(abs(np.array(diff))),groups=[])
    assert np.all(np.isfinite(delta)) and max(abs(np.array(diff)))<1.e-3
    for lo,hi in [(0.,.02),(.02,.04),(.04,.065)]:
        mask=(R>=lo)&(R<hi)
        row=dict(range_mm=[lo,hi],n=int(mask.sum()),absolute_error=stats(delta[mask]),
                 peak_reference_N=np.max(abs(ref[mask]),axis=0).tolist())
        summary['groups'].append(row)
        print(tag,lo,np.round(row['absolute_error']['p95'],5),np.round(row['absolute_error']['max'],5))
    header=['D_mm','x_mm','y_mm','r_mm']+[a+b+'_N'for a in ('reference_','compiled_')for b in names]
    np.savetxt(home/'验证'/(tag+'_偏心交叉.csv'),np.c_[D,X,Y,R,ref,estimate],delimiter=',',fmt='%.11g',header=','.join(header),comments='')
    (home/'验证'/(tag+'_偏心交叉.json')).write_text(json.dumps(summary,indent=2))
if __name__=='__main__':check(Path(sys.argv[1]).resolve())
