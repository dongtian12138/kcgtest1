"""Independent read-only check of the nonlocal self-clearance screen.
Run the existing fallback box test over *every* rod sample, regardless of
the more inexpensive chord projection. Never change the native check."""
from 进度 import *
def run(v,t):
    p,g,o=paths(v,t);f=p/'clearance.json'
    r=read(f);h=read(p/'manifest.json')
    assert sha(f)==h['clearance.json']and sha(p/'harness.f64')==h['harness.f64']
    w=raw(p/'harness.f64',240)
    assert len(w)==r['cover_samples'] and len(w)>1 and r['cable_nodes']==33
    sys.path.insert(0,str(cmodel(v)))
    from twin.harness import nodes
    with np.load(p/'finish/carry.npz')as z:terminal=z['wire']
    x=w[:,32:131].reshape(-1,33,3)
    last=max(float(terminal[85])*1000.,float(np.linalg.norm(nodes(terminal)-x[-1],axis=1).max()))
    move=np.r_[1000.*w[1:,8],last]+1.e-5
    assert np.all(np.isfinite(move)) and np.min(move)>=0.
    R=r['cable_radius']
    assert np.max(abs(w[:,30]-R))<1.e-9
    # The stock 32-element rod excludes the two local neighbours.
    j,k=np.triu_indices(32,3)
    assert len(j)==435
    worst=1.e9;index=None
    for start in range(0,len(x),512):
        b=x[start:start+512]
        low=np.minimum(b[:,:-1],b[:,1:]);high=np.maximum(b[:,:-1],b[:,1:])
        sep=np.maximum(0.,np.maximum(low[:,j]-high[:,k],low[:,k]-high[:,j]))
        pairs=np.sqrt(np.einsum('ijk,ijk->ij',sep,sep))
        clear=pairs-2.*move[start:start+len(b),None]-2.*R
        f0,pair=np.unravel_index(clear.argmin(),clear.shape)
        if clear[f0,pair]<worst:
            worst=float(clear[f0,pair]);index=(int(start+f0),int(j[pair]),int(k[pair]))
    # Preserve each original link or fixture bound. Only the self
    # estimate receives a second independently sufficient lower bound.
    q={k:d-R for k,d in r['cable_all'].items()}
    native_bound=min(q.values());assert abs(r['cable_reserve_mm']-native_bound)<1.e-9
    original=q['self'];q['self']=max(q['self'],worst)
    mass=dict(controller=v,case=t,rows=len(w),pairs_per_row=len(j),registered=sha(f),rod=h['harness.f64'],
        geometry=sha(cmodel(v)/'finish/loom_clear.py'),hash=sha(Path(__file__)),source_unchanged=True,
        original_limiter=r['limiting'],original_lower_mm=native_bound,native_self_bound_mm=original,box_self_lower_mm=worst,
        limiting_sample=index,time_s=float(w[index[0],0]),node_motion_bound_mm=float(move.max()),
        tighter_limiter=min(q,key=q.get),tighter_lower_mm=min(q.values()),wire_table_seconds=r['table_contact_seconds'],
        hand_bound_mm=min(q[key]for key in r['hand_trace']))
    write(o/'线束余量复查.json',mass)
    print(t,mass['original_limiter'],native_bound,'box',round(worst,5),mass['tighter_limiter'],mass['tighter_lower_mm'])
if __name__=='__main__':assert __debug__;run(*sys.argv[1:3])
