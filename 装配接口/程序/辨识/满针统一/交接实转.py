"""Unscored comparison of actual rigid-body tilt and observed load during regrip.
Compare by the same phase index. No trajectory is edited, combined, or replayed."""
from 轴系短段 import *
from scipy.spatial.transform import Rotation as Rot

def analyze(v,t,policy,last):
    base='P76'
    workdir,head=work(v,t,policy,last)
    change=read(head)
    assert not change['scored'] and change['launch']==sha(workdir/'登记.json')
    stage=buffer(workdir)
    p,g,o=paths(base,t)
    assert change['start_state']==sha(p/'start/carry.npz')
    src=cmodel(base);sys.path[:0]=[str(src/'finish'),str(src)]
    from clear import transforms
    from twin.arm import H_B,flip
    assert spec(v)['assembly']['data/grasp.xml']==spec(base)['assembly']['data/grasp.xml']
    ref=np.linalg.inv(np.array(read(p/'pickup/parameters.json')['socket']))
    def collect(before):
        fs=lines(p/'finish/trajectory.csv.forces' if before else stage/'trace.csv.forces')
        fs=[r for r in fs if int(r['index'])>=0 and int(r['index'])<=last]
        steps=sum(int(r['steps']) for r in fs)
        def grab(file,orig,n,source):
            if before:return reference_rows(base,t,source/orig,n,0,steps)
            z=raw(stage/file,n)
            assert sha(stage/file)==change['initial_same_steps'][file]['sha']
            return z[:steps]
        q=grab('trace.csv.poses','trajectory.csv.poses',31,p/'finish')
        W=grab('2.f64','2.f64',22,g)
        X=grab('thread.f64','m2_steps.f64',18,p/'finish')
        assert len(W)==len(X)==len(q)==steps and len(q)>0
        i=0;items=[]
        for row in fs:
            count=int(row['steps']);k=int(row['index'])
            if count==0:continue
            I=slice(i,i+count)
            A=q[I];F=W[I];P=X[I];i+=count
            # At most 1/240 s between observations and both action endpoints.
            sel=np.unique(np.r_[np.arange(0,count,32),count-1]);Q=transforms(A[sel])
            wrist=ref@Q[:,8]@(H_B@flip)
            T=wrist[:,:3,:3]
            theta=np.degrees(np.arctan2(np.linalg.norm(T[:,2,:2],axis=1),T[:,2,2]))
            collar=ref@Q[:,-1]
            contact=np.all(F[:,[16,10,4]]>0.,axis=1)
            h=F[:,[19,13,7]]
            roll=np.degrees(float(row['spin1'])-float(row['spin0']))
            a=dict(j=k,mode=int(row['act']),steps=count,kinematic_samples=len(sel),
                   median_tilt_deg=float(np.median(theta)),peak_tilt_deg=float(np.max(theta)),end_tilt_deg=float(theta[-1]),
                   min_reference_height_mm=float(wrist[:,2,3].min()),center_error_at_end_mm=float(np.linalg.norm(wrist[-1,:2,3])),
                   relative_slide_at_end_mm=float(wrist[-1,2,3]-collar[-1,2,3]),
                   peak_N=h.max(0).tolist(),triple_fraction=float(contact.mean()),tooth_sum_peak_N=float(P[:,9].max()),
                   active_pairs=int(P[-1,13]),seat_N=float(P[-1,10]),minimum_gap_mm=float(P[:,17].min()),
                   ring_motion_deg=float(roll),end_depth_mm=float(P[-1,16]),advance_mm=float(row['depth1'])-float(row['depth0']))
            items.append(a)
        return items
    before=collect(True);after=collect(False)
    assert all(before[i]['j']==row['j'] and before[i]['mode']==row['mode']for i,row in enumerate(after[:min(6,len(before))]))
    a=spec(v)['assembly']
    output=dict(v=v,t=t,policy=policy,requested_end=last,before_version=base,reference=sha(o/'登记.json'),
                neutral_axis_check=sha(O/base/'交接轴系核对.json'),sample_rate=240,forces_hz=7680,
                static_frame=a['twin/arm.py'],kinematics=a['twin/clearance.py'],source=sha(Path(__file__)),
                candidate=sha(head),before=before,after=after,score=False)
    write(head.with_name(head.stem+'-实转.json'),output)
    print(t,'phase, nominal tilt and observed peak then advance and ring rotation')
    for label,k in [('before',before),('after',after)]:
        for r in k:
            if r['j'] not in (9,10,13,28,43,58) and r['j']!=k[-1]['j']:continue
            print(label,r['j'],round(r['median_tilt_deg'],3),round(max(r['peak_N']),3),
                  round(r['advance_mm'],4),round(r['ring_motion_deg'],2),round(r['triple_fraction'],3))
if __name__=='__main__':assert __debug__;analyze(*sys.argv[1:4],int(sys.argv[4]))
