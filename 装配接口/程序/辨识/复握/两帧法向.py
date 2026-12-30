"""Post-audit proposal. Apply the projected scatter only when BOTH frames
carry valid image normals. With one or both absent, the original pair of
raw scatter checks must pass without assistance. Not a regrade."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
here=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dual(src):
    a='pair=[shell(read(*x),demand is not None,local_check=False,axis=axis) for x,axis in zip(frames,observed)]'
    b="pair=paired_shells([read(*x)for x in frames],observed,demand is not None)"
    helper="""def paired_shells(points,observed,fan):
    # A projected dispersion may not create a new acceptance when
    # the two-axis drift and clamp-reserve tests cannot both run.
    if len(points)!=2 or len(observed)!=2:raise ValueError("two depth frames required")
    axes=observed if all(observed) else (None,None)
    return [shell(p,fan,local_check=False,axis=n) for p,n in zip(points,axes)]


"""
    before='def confirmed('
    if src.count(a)!=1 or src.count(before)!=1:raise ValueError('unexpected projection')
    return src.replace(a,b).replace(before,helper+before)
def test(m,t,out,group):
    from 试提点云 import read_inputs
    sys.path[:0]=[str(m),str(m/'finish')]
    from twin import proof
    from twin.inhand import estimate
    raw=m/'twin/proof.py';src=raw.read_text();text=dual(src)
    ns=dict(vars(proof));exec(compile(text,'<paired>','exec'),ns)
    frames,y=read_inputs(t)
    axes=estimate(frames)[2];assert all(axes)
    cloud=[proof.read(*f)for f in frames]
    def evaluate(points,directions,use_pair):
        if use_pair:pair=ns['paired_shells'](points,directions,True)
        else:pair=[proof.shell(x,True,local_check=False,axis=k)for x,k in zip(points,directions)]
        return proof.retained(*pair,y['proof_hand'],directions,np.array([y['proof_min']]),y['proof_dq'])['reason']
    target=evaluate(cloud,axes,True)
    assert target==evaluate(cloud,axes,False)
    assert all(new==proof.shell(x,True,local_check=False,axis=k)for new,x,k in zip(ns['paired_shells'](cloud,axes,True),cloud,axes))
    from twin.inhand import face
    tests=[]
    for j in range(2):
        shadow=cloud.copy()
        # Remove the inner annulus and retain outer metal where visible.
        w=cloud[j];norm=np.linalg.norm(w[:,:2],axis=1)
        shadow[j]=w[~((norm<15.)&(w[:,2]>27.))]
        est=[face(x)for x in shadow];assert est[j]is None and est[1-j]is not None
        base=evaluate(shadow,[None,None],True)
        per=evaluate(shadow,est,False)
        new=evaluate(shadow,est,True)
        assert new==base
        tests.append(dict(blocked=j,per_frame=per,paired=new,reference=base,point_count=len(shadow[j])))
    out.mkdir(exist_ok=True,parents=True)
    doc=dict(group=group,reference=sha(raw),code=sha(Path(__file__)),candidate=hashlib.sha256(text.encode()).hexdigest(),
             matched_both=target,missing=tests,depth=sha(t/'pickup/depth.npz'),evaluation_only=True)
    (out/(group+'.json')).write_text(json.dumps(doc,indent=1)+'\n')
    print(group,target,[(x['per_frame'],x['paired'])for x in tests])
if __name__=='__main__':
    assert __debug__;test(*[Path(p).resolve()for p in sys.argv[1:4]],sys.argv[4])
