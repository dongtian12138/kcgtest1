"""Independent lower bound for the added wrist envelope vs iiwa link 4.
Retain the original per-motion displacement certificates. Evaluate both box
frames for every state and add a lower bound using a projected mesh interval.
All outputs are post-processing only. No continuous-time assertion."""
from pathlib import Path
import sys,os,math,inspect,hashlib
import numpy as np
from 比对实参 import report,read,write,sha,root
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'回放'))
import 腕座净空 as reference
from 安装核对 import geo
def anchors(m,t,viewer,out):
    # Rebuild L's grouped positions using the immutable reader so the same
    # interpolation radius, pickup, handover and late integration states enter.
    src=inspect.getsource(reference.verify)
    marker="    witness=None"
    assert src.count(marker)==1
    subset=src.split(marker)[0]+'    return v,err,boxes,links,steps\n'
    env=dict(reference.verify.__globals__)
    exec(compile(subset,'original anchor extraction','exec'),env)
    return env['verify'](m,t,viewer,out)
def evaluate(U,v,tag):
    e=U/v/'新策略/联试整程';m=e/'A/模型';t=e/'整程'/tag;o=report/v/'地面'
    viewer=root.parent/'交付件/同版地面'/v
    previous=o/'腕座净空'/(tag+'.json');base=read(previous)
    poses,err,boxes,links,steps=anchors(m,t,viewer,o)
    assert base['source']==sha(t/'manifest.json')and steps==base['last_physics_step'] and base['samples']==len(poses)
    assert abs(err[8]-base['displacement_error_mm'])<1.e-9
    from twin.clearance import transforms
    from twin.data import surface
    T=transforms(poses);H=T[:,8];O=T[:,4]
    Q=H[:,:3,:3].transpose(0,2,1)@O[:,:3,:3]
    D=np.einsum('nji,nj->ni',H[:,:3,:3],O[:,:3,3]-H[:,:3,3])
    nm,C,Z=links[4];assert nm=='iiwa_link_4'
    R=Q.transpose(0,2,1);P=D+Q@C;scale=float(err[4]+err[8])
    V,F=surface('link_'+nm);V=np.unique(V.astype(float),axis=0)
    layers,_=geo(viewer/'回放数据')
    def bound(x,extent):
        return np.linalg.norm(np.maximum(0.,np.abs(x)-extent),axis=1)
    def support(A,Y):
        return np.einsum('bi,bi->b',A,Y)
    def info(s):
        k=int(np.argmin(s))
        return dict(anchor=int(k),t_s=float(poses[k,0]),lower_mm=float(s[k]-scale),raw_mm=float(s[k]))
    records={};old=1e9
    for label,(lo,hi) in boxes.items():
        B=(hi+lo)*.5;W=(hi-lo)*.5
        one=bound(P-B,np.abs(Q)@Z+W)
        two=bound(np.einsum('nij,nj->ni',R,B-P),np.abs(R)@W+Z)
        both=np.maximum(one,two);tight=both.copy()
        # Use support of every vertex only where boxes do not yet certify
        # 10 mm. This value controls computation, never acceptance or scoring.
        ids=np.flatnonzero(both-scale<10.)
        A=(np.unique(layers[label].reshape(-1,3),axis=0)if label in layers else
            np.array([[x,y,z]for x in (lo[0],hi[0])for y in (lo[1],hi[1])for z in (lo[2],hi[2])]))
        for b0 in range(0,len(ids),96):
            ix=ids[b0:b0+96];n=P[ix]-B;n/=np.maximum(1.e-12,np.linalg.norm(n,axis=1,keepdims=True))
            local=np.einsum('nij,nj->ni',R[ix],n)
            plane=support(n,D[ix])+(local@V.T).min(1)-(n@A.T).max(1)
            tight[ix]=np.maximum(tight[ix],plane)
        old=min(old,info(one)['lower_mm'])
        records[label]=dict(hand_box=info(one),link_box=info(two),combined=info(both),support=info(tight),projected=len(ids),
                            n_vertices=len(A))
    report0=base['bounds_mm'][nm];lo=min(x['support']['lower_mm']for x in records.values())
    assert lo+1e-7>=report0 and old<=report0+1.e-6
    doc=dict(version=v,name=tag,observer=sha(Path(__file__)),reference=sha(previous),same_anchors=len(poses),steps=steps,
         name_arm=nm,arm_vertices=len(V),budget=scale,previous_lower_mm=report0,refined_lower_mm=lo,
         records=records,affects_score=False,discrete_only=True)
    write(o/'腕座复核'/(tag+'.json'),doc)
    print(v,tag,len(poses),steps,'old',report0,'new',lo,'moving allowance',scale)
    print([(k,round(a['support']['lower_mm'],3),a['projected'])for k,a in records.items()])
if __name__=='__main__':assert __debug__;evaluate(Path(sys.argv[1]),*sys.argv[2:4])
