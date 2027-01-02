"""Is the axial imbalance across tips visible to the controller before a
load spike? Compare the actual recorded contact resultant with
already-delivered estimator packets. No future signals in the estimates."""
from 进度 import *
from 封存 import sample

def inspect(v,t):
    p,g,o=paths(v,t)
    d=O/v/'分配边界'/(t+'.json')
    ref=read(d)
    q=sample(v,t,'主试/finish/trajectory.csv.guard',78)
    f=sample(v,t,'监测/2.f64',22)
    z=sample(v,t,'主试/digits.f32.contact',30,'<f4')
    assert hashlib.sha256(memoryview(q)).hexdigest()==ref['force_sources']['finish/trajectory.csv.guard']
    assert hashlib.sha256(memoryview(z)).hexdigest()==ref['force_sources']['digits.f32.contact']
    assert hashlib.sha256(memoryview(f)).hexdigest()==read(o/'指力口径.json')['channels']['finish']['digest']
    ix=round(float(lines(p/'finish/trajectory.csv.forces')[0]['t0'])*1920.)
    assert len(f)+ix==len(z)
    # At every non-overlapping packet window take one time, the physical
    # peak across all three tips. Keep only simultaneous pure ring contact.
    s=f[32:32*len(q),7:20:6].reshape(-1,32,3)
    h=s.max(axis=2);ids=np.flatnonzero(h.max(1)>30.)
    at=q[ids,0].astype(int)+h.argmax(axis=1)[ids];q0=f[at]
    ok=((q0[:,[5,11,17]]>0.)&(q0[:,[4,10,16]]==q0[:,[5,11,17]])).all(1)
    ids=ids[ok];at=at[ok]
    assert len(ids)==ref['clean_packets'] and min(ids)>24
    # Reaction on the digit is opposite the force on the plug.
    truth=-z[at+ix,3:27:9].astype(float)
    pos=int(np.argmax(f[at,7:20:6].max(1)))
    assert at[pos]+1==ref['peak']['physical_step']
    assert np.array_equal(-truth[pos,::-1],ref['peak']['axis_N'])
    heavy=f[at,7:20:6].argmax(1)
    def normalize(a):return a-a.mean(axis=1)[:,None]
    tr=normalize(truth);metrics=[]
    # Positive dot product means a command to unload the estimated
    # difference is pointed toward the observed difference in this frame.
    for lag in (0,2,11,24):
        x=q[ids-lag,49:52]
        a=normalize(x)
        assert (q[ids-lag,0]<=at).all()
        prod=(a*tr).sum(1)
        norm=np.linalg.norm(a,axis=1)*np.linalg.norm(tr,axis=1)
        angles=np.divide(prod,norm,out=np.zeros_like(prod),where=norm>0.)
        same=(q[ids-lag,1]==q[ids,1])
        metrics.append(dict(lag_packets=lag,lag_ms=lag*1000./240,consistent_action=int(same.sum()),
           pos=int((prod>0).sum()),opposed=int((prod<0).sum()),cos_mean=float(angles.mean()),
           largest_at_peak=x[pos,::-1].tolist(),dot_at_peak=float(angles[pos]),
           absolute_estimation_error_N=float(abs(a-tr).mean())))
    most=np.arange(len(at))
    summary=dict(t=t,source=sha(d),reader=sha(Path(__file__)),scored=False,total=len(at),
         net_N=truth[pos,::-1].tolist(),span_N=float(np.ptp(truth[pos])),peak_finger=3-int(heavy[pos]),
         heaviest_is_pushing_most=int((heavy==truth.argmax(1)).sum()),
         heaviest_opposes_another=int(((truth[most,heavy]>0.)&(truth.min(1)<0.)).sum()),
         drive_packets=int((q[ids,2]==6).sum()),series=metrics)
    write(O/v/'轴向分担'/(t+'.json'),summary)
    print(t,len(ids),np.round([m['pos']/len(ids) for m in metrics],3),np.round([m['dot_at_peak']for m in metrics],2),flush=True)
if __name__=='__main__':
    assert __debug__;v=sys.argv[1]
    for t in read(O/v/'统一实跑表.json')['main']:inspect(v,t)
