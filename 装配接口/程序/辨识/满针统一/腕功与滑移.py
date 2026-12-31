"""Independent power and angle audit from physical-rate trajectories.
The controller's integral uses the encoder and delayed wrist wrench;
it is intentionally not identified with rotation of the metal sleeve."""
from 进度 import *
import mujoco as mj
from scipy.spatial.transform import Rotation as R
from 受力全窗 import worst
def quaternion(x):return R.from_quat(np.roll(x,-1,axis=-1)).as_matrix()
def rz(angles):
    c,s=np.cos(angles),np.sin(angles)
    r=np.zeros((len(c),3,3));r[:,0,0]=c;r[:,1,1]=c;r[:,0,1]=-s;r[:,1,0]=s;r[:,2,2]=1.
    return r
def axes(m,q):
    hand=np.eye(3)
    for j in range(7):
        ix=m.jnt_bodyid[j]
        assert m.body(ix).name=='iiwa_link_'+str(j+1) and np.allclose(m.jnt_axis[j],[0.,0.,1.])
        hand=hand@quaternion(m.body_quat[ix])@rz(q[:,j]-m.qpos0[j])
    hand=hand@quaternion(m.body('frozen_hand').quat)
    shell=quaternion(q[:,24:28])
    ring=shell@quaternion(m.body('ring').quat)@rz(q[:,29]-m.qpos0[29])
    # Reevaluate poses at independent points in the official MuJoCo model.
    d=mj.MjData(m)
    for k in np.linspace(0,len(q)-1,7).astype(int):
        d.qpos[:]=q[k];mj.mj_kinematics(m,d)
        for name,b in [('instrumented_tool',shell),('ring',ring),('frozen_hand',hand)]:
            assert np.max(abs(d.body(name).xmat.reshape(3,3)-b[k]))<1.e-8
    axis=-shell[:-1,:,2]
    def rate(r):
        step=r[1:]@r[:-1].transpose(0,2,1)
        return np.einsum('ij,ij->i',axis,R.from_matrix(step).as_rotvec())
    h,c,n=map(rate,[hand,shell,ring]);delta=np.diff(q[:,29])
    assert max(abs(n-c-delta))<1e-8
    return h,c,n,delta

def motion(m,q,force,contact):
    assert len(q)-1==len(force)==len(contact)and abs(np.diff(q[:,0])-1./7680).max()<1.e-8
    dh,dc,dn,roll=axes(m,q[:,1:])
    moment=.001*force[:,[20,14,8]]
    active=force[:,[17,11,5]]
    all_force=force[:,[16,10,4]]
    covered=(active>0.)&(all_force==active)
    z=contact[:,:27].reshape(-1,3,9)[:,::-1].astype(float)
    arc=np.divide(z[:,:,7],active,out=np.zeros_like(active),where=covered).sum(0)/7680.
    slip=np.where(covered,z[:,:,8],0.).sum(0)/7680.
    fingertip=force[:,[19,13,7]]
    D=lambda x:float(np.degrees(np.sum(x)))
    return dict(steps=len(dh),time_s=len(dh)/7680,j7_deg=D(np.diff(q[:,7])),
       hand_deg=D(dh),body_deg=D(dc),ring_deg=D(dn),relative_deg=D(roll),relative_range_deg=float(np.degrees(np.ptp(q[:,30]))),
       hand_ring_deg=D(dh-dn),pressure_weighted_mm=arc.tolist(),slip_work_J=slip.tolist(),
       single_part_rows=covered.sum(axis=0).tolist(),mixture_rows=(active!=all_force).sum(axis=0).tolist(),
       projected_torque_work_J=(moment.T@dn).tolist(),peak_N=fingertip.max(0).tolist(),
       peak10_N=[worst(g,10)[0]for g in fingertip.T],peak100_N=[worst(g,100)[0]for g in fingertip.T])
def profile(m,d,t,first,ordinal,before=None):
    # In the full run digit contacts also include the entry phase.
    name='trajectory.csv'if t else'trace.csv'
    table=lines(d/(name+'.forces'));w=raw(d/(name+'.guard'),78)
    z=raw(d/(name+'.poses'),31)
    p=raw((t if t else d)/'2.f64',22)
    k0=round(float(table[0]['t0'])*1920.)if t else 0
    contact=raw((d.parent if t else d)/'digits.f32.contact',30,4)[k0:]
    assert len(contact)==len(z)==len(p)
    start=int(w[0,0])-round(w[0,3]*7680)
    def phase(number):
        i=sum(int(r['steps'])for r in table if 0<=int(r['index'])<number)
        end=i+int(next(r['steps']for r in table if int(r['index'])==number))
        if i==0:
            assert before is not None
            q=np.vstack((before,z[:end]))
        else:q=z[i-1:end]
        data=motion(m,q,p[i:end],contact[i:end])
        gw=w[w[:,1]==number]
        x=gw[:,58:61].max(axis=1)>30.
        l,r=np.nonzero(np.diff(np.r_[0,x.astype(int),0]))[0].reshape(-1,2).T
        data['high_packets']=int(np.max(r-l,initial=0))
        data['risk_peak_N']=gw[:,58:61].max(0)[::-1].tolist()
        return data
    if ordinal in ('drive','hold'):return phase(first)
    v=w[w[:,1]==first];assert len(v)>=600 and v[0,2]==5
    x=v[:600,0].astype(int)-start
    assert np.all(np.diff(x)==32)and x[0]>0
    a,b=int(x[0]),int(x[-1])
    mvt=motion(m,z[a-1:b],p[a:b],contact[a:b])
    u=lines(d/(name+'.reserve'))
    log=next(k for k in u if int(k['index'])==first)
    mvt.update(first_packet=int(v[0,0]),last_packet=int(v[599,0]),encoder_deg=float(log['arm_roll_deg']),
               measured_work_J=float(log['net_work_J']))
    return mvt
def inspect(v,t):
    p,g,o=paths(v,t);m=mj.MjModel.from_binary_path(str(p/'start/live.mjb'))
    if t=='short':
        raise ValueError('use probe')
    z=read(o/'整程.json');assert z['short_verified']
    j,=[r['turn']for r in z['openings']if r['permit']]
    doc={name:profile(m,p/'finish',g,j+i,name)for i,name in enumerate(('drive','hold','test'))}
    save(doc,o/'腕功与滑移.json',z['record'])
def probe():
    m=mj.MjModel.from_binary_path(str(paths('P52','C_L01')[0]/'start/live.mjb'))
    first=D/'P52/后继/swivel/C_L01_179_213/记录'
    drive=D/'P52/同抓/swivel/shared_duty/C_L01_193_198/记录'
    hold=D/'P52/卸载段/swivel/shared_duty/pulse_speed/C_L01_194_198/记录'
    j=sum(int(q['steps'])for q in lines(first/'trace.csv.forces')if 0<=int(q['index'])<193)
    z=raw(first/'trace.csv.poses',31)[j-1]
    n=int(lines(drive/'trace.csv.forces')[0]['steps'])
    origin=raw(drive/'trace.csv.poses',31)[n-1]
    data=dict(approach_unscored=profile(m,drive,None,193,'drive',z),
              original_hold=profile(m,drive,None,194,'hold'),
              hold=profile(m,hold,None,194,'hold',origin),test=profile(m,hold,None,195,'test'))
    save(data,O/'P54/短段腕功与滑移.json',sha(O/'P54/末段卸载复核.json'))
def save(doc,path,r):
    for k,z in doc.items():
        print(k,z['steps'],np.round([z['hand_deg'],z['ring_deg'],z['relative_deg'],sum(z['slip_work_J']),sum(z['projected_torque_work_J'])],8),
              z.get('high_packets'),np.round(z['peak10_N'],2))
    write(path,dict(input=r,measurements=doc,reader=sha(Path(__file__)),hz=7680,
          test_window='599 intervals between first and last of 600 packets. Projection is torque times absolute axial ring rotation only. Slip work excludes any mixed contact with a different part.'))
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:] == ['probe']:probe()
    else:inspect(*sys.argv[1:])
