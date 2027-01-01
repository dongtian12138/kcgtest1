"""Only examine finished actions with absolutely no pad contact.
Check motion of collar relative to shell from the hinge. Check both
relative to socket independently. Do not identify the cause as friction
from kinematics. A post hoc metric never grants completion or a vote.
"""
from 进度 import *
from 封存 import reference_rows
from scipy.spatial.transform import Rotation

def windows(lines0):
    start=0;group=[]
    for a in lines0:
        j=int(a['index'])
        if j<0:continue
        m=int(a['steps'])
        clear=int(a['hand_contact_steps'])==0 and int(a['no_ring'])==m and m
        if not clear and group:
            yield group;group=[]
        if clear:group.append((a,start,start+m))
        start+=m
    if group:yield group

def record(span,p,g,source):
    k,j=int(span[0][0]['index']),int(span[-1][0]['index'])
    a=span[0][1];b=span[-1][2]
    # phases use the first and last in-phase poses, *after* the step.
    dl=float(span[-1][0]['spin1'])-float(span[0][0]['spin0'])
    t0=float(span[0][0]['t0']);t1=float(span[-1][0]['t1'])
    return dict(first=k,last=j,row0=a,row1=b,seconds=t1-t0,
                max_thread_normal_N=max(float(z[0]['max_thread'])for z in span),
                spin_delta_deg=math.degrees(dl))
def verify(v,t):
    p,g,o=paths(v,t);fs=p/'finish/trajectory.csv.forces';x=read(o/'整程.json')
    assert sha(fs)==read(p/'manifest.json')['finish/trajectory.csv.forces']
    summary=read(g/'summary.json')
    assert sha(p/'result.json')==x['record']==summary['evidence_sha']
    allrows=[record(s,p,g,fs)for s in windows(lines(fs))]
    assert allrows
    largest=max(allrows,key=lambda z:abs(z['spin_delta_deg']))
    a=largest['row0'];b=largest['row1']
    q=reference_rows(v,t,p/'finish/trajectory.csv.poses',31,max(0,a-1),b)
    f=reference_rows(v,t,g/'2.f64',22,a,b)
    assert len(f)==b-a and not np.any(f[:,[7,13,19]]) and np.isfinite(q).all()
    socket=np.array(read(p/'pickup/parameters.json')['socket'])
    r=Rotation.from_quat(np.roll(q[:,25:29],-1,axis=1)).as_matrix()
    R=socket[:3,:3].T@r
    # +spin gives CW, looking along the shell from the cable side.
    shell=-np.unwrap(np.arctan2(R[:,1,0],R[:,0,0]))
    # This is the azimuth of the ring's material +x axis projected
    # onto the socket xy plane. Its initial 180-degree sign cancels.
    cs=np.cos(q[:,30]);sn=np.sin(q[:,30])
    wx=-cs*R[:,0,0]+sn*R[:,0,1];wy=-cs*R[:,1,0]+sn*R[:,1,1]
    ring=-np.unwrap(np.arctan2(wy,wx))
    values=np.stack([q[:,30],ring,shell],1)
    delta=np.degrees(values[-1]-values[0])
    deviation=float(abs(delta[0]-largest['spin_delta_deg']))
    assert deviation<1e-5 or abs(float(np.degrees(values[-1,0]-values[1,0]))-largest['spin_delta_deg'])<1e-5
    report=dict(v=v,t=t,source=sha(Path(__file__)),trial=sha(o/'登记.json'),record=sha(fs),
              full_verdict=x['original'],reader_only=True,windows=allrows,largest=largest,
              turn_deg=delta.tolist(),definition=['hinge collar relative to plug','ring CW projected on socket','plug CW projected on socket'],
              pose_first_row=max(0,a-1),pose_count=len(q),series=hashlib.sha256(q.tobytes()).hexdigest(),
              zero_contact_rows=len(f),effort=hashlib.sha256(f.tobytes()).hexdigest())
    write(o/'无指旋转.json',report)
    print(v,t,largest['first'],largest['last'],np.round(delta,3),len(f),flush=True)
if __name__=='__main__':
    assert __debug__
    for test in sys.argv[1:]:verify(*test.split('/'))
