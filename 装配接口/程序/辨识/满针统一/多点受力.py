"""Offline P60 diagnosis of a peak normal sum. No dynamics or contacts
are changed. Recover a compatible set of normal weights from the actual
stored pressure moments and the active geometry. No simulator re-step.
"""
from 进度 import *
import itertools
import mujoco as mj
from 封存 import sample,reference_rows

def trace():
    v,t='P60','C_L09'
    p,g,o=paths(v,t)
    assert read(o/'整程.json')['original']=='STOP_GUARD'
    signals=read(g/'summary.json')['stages'];phase=signals['finish']
    a=sample(v,t,'监测/2.f64',22)
    i=int(a[:,10].argmax());s=a[i].copy();times=a[:,0]
    assert i>0 and s[10]==s[11] and s[15]==0 and s[10]==phase['per_finger_normal_peaks_N'][1]
    k=i+sum(signals[x]['steps']for x in ('transfer','entry'))
    h=sample(v,t,'主试/digits.f32.contact',30,'<f4')[k,9:18].copy()
    term=sample(v,t,'主试/digits.f32.split',24,'<f4')[k,8:16].copy()
    assert abs(term[7]-3)<1e-6 and abs(term[4]-term[5])<1.e-5
    forces=sample(v,t,'主试/digits.f32',24,'<f4')[k].copy()
    assert abs(forces[1]-s[10])<3e-6 and abs(np.linalg.norm(forces[18:21])-s[13])<3.e-6
    primary=p/'finish/trajectory.csv'
    logs=lambda ext:lines(Path(str(primary)+'.'+ext))
    actuations=logs('forces')
    offset=0
    for step in actuations:
        n=int(step['steps'])
        if offset<=i<offset+n:break
        offset+=n
    assert step['index']=='343' and step['act']=='6'
    state=reference_rows(v,t,p/'finish/trajectory.csv.poses',31,i-1,i+1)
    assert abs(state[1,0]-s[0])<1e-7
    m=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));d=mj.MjData(m)
    with np.load(p/'start/carry.npz')as data:mj.mj_setState(m,d,data['live'],mj.mjtState.mjSTATE_INTEGRATION)
    d.qpos[:]=state[0,1:];mj.mj_fwdPosition(m,d)
    b=d.body('instrumented_tool');z=b.xmat.reshape(3,3)[:,2]
    n,moment=[],[]
    ring=d.body('ring');matrix=ring.xmat.reshape(3,3)
    for c in d.contact:
        g1,g2=c.geom;sg=1.
        if m.geom_bodyid[g1]==ring.id:g1,g2=g2,g1;sg=-1.
        if m.geom_bodyid[g2]!=ring.id or not m.geom(g1).name.startswith('f2'):continue
        y=sg*c.frame[:3];rel=c.pos-b.xpos;height=z@rel
        moment.append([1,np.linalg.norm(np.cross(rel,z)),height,height**2,z@y,.001*z@np.cross(rel,y)])
        n.append(dict(pad=m.geom(g1).name,land=m.geom(g2).name,dist=c.dist,friction=c.friction[0],dim=c.dim,
             point_mm=(matrix.T@(c.pos-ring.xpos)).tolist(),direction=(matrix.T@y).tolist()))
    W=np.asarray(moment).T
    target=np.array([s[10],h[1],h[2],term[6],term[0],term[2]])
    assert np.all(abs(target)>1.e-3)
    fit=[]
    for dominant,left,right in itertools.permutations(range(len(n)),3):
        if left>=right:continue
        f=np.zeros(len(n));f[dominant]=s[12];f[left]=s[10]-s[12]
        ratio=(W[:,left]-W[:,right])/target
        shift=((W@f-target)/target)@ratio/(ratio@ratio)
        f[left]-=shift;f[right]=shift
        if min(f)<0 or max(f)>s[12]:continue
        fit.append((float(np.max(abs((W@f-target)/target))),f.tolist()))
    fit.sort()
    assert fit[0][0]<1.e-6 and fit[1][0]>1.e-3
    idx=np.flatnonzero(np.array(fit[0][1])>0.)
    angles=[]
    for j,l in itertools.combinations(idx,2):
        v1,v2=n[j],n[l]
        delta=np.linalg.norm(np.subtract(v1['point_mm'],v2['point_mm']))
        angle=np.rad2deg(np.arccos(np.clip(np.dot(v1['direction'],v2['direction']),-1.,1.)))
        angles.append([int(j),int(l),float(delta),float(angle)])
    w=sample(v,t,'主试/finish/trajectory.csv.sensing',14)
    history=[]
    for row in actuations:
        j=int(row['index'])
        if int(row['act'])!=6:continue
        y=w[w[:,1]==j]
        history.append(dict(index=j,start_goal_deg=float(y[0,10]),wrist_deg=float(y[0,5]-y[-1,5]),
            spin_deg=math.degrees(float(row['spin1'])-float(row['spin0'])),advance_mm=float(row['depth1'])-float(row['depth0']),
            final_mm=float(row['depth1'])))
    repeated=[x for x in history if x['index']>=238]
    assert len(repeated)==13 and np.ptp([x['start_goal_deg']for x in repeated])<1e-7
    data=dict(reader=sha(Path(__file__)),primary=sha(o/'整程.json'),meter=sha(g/'summary.json'),record_only=True,
        case=t,version=v,sim_s=float(s[0]),motion=int(step['index']),age_s=(i-offset+1)/7680,stage_step_zero=i,
        normal_sum_N=s[10],single_N=s[12],resultant_N=s[13],resultant_phase_max_N=max(a[:,13]),
        friction_norm_sum_N=float(term[4]),positive_count=int(term[7]),
        over40_ms=float((a[:,10]>40.).sum()/7.68),over50_ms=float((a[:,10]>50.).sum()/7.68),
        moments=target.tolist(),candidate_faces=n,relative_error=fit[0][0],next_error=fit[1][0],estimate_N=fit[0][1],
        pairs_index_mm_deg=angles,history=history,
        note='The three positive contacts and total and largest normal are logged. Surface allocation is inferred. Solver contact forces are not measured pressures.')
    write(o/'多点受力.json',data)
    print(t,step['index'],s[10],s[12],s[13],fit[0],angles)
if __name__=='__main__':assert __debug__;trace()
