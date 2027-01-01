"""Offline diagnostic of the hand with respect to the eight-sector sleeve.
The ring frame and true angles are explicitly unavailable to control.
Phase refers to the fixed finger's distal body centre, not a unique
microscopic contact. Pressure is independent and comes from its ledger."""
from 进度 import *
from 封存 import reference_rows
import mujoco as mj

def audit(v,t,indices,sub=None):
    p,g,o=paths(v,t);m=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));state=mj.MjData(m)
    with np.load(p/'start/carry.npz')as z:mj.mj_setState(m,state,z['live'],mj.mjtState.mjSTATE_INTEGRATION)
    if sub:
        trace=sub/'trace.csv';journal=sub/'2.f64';trial=sha(sub.parent/'登记.json')
    else:
        trace=p/'finish/trajectory.csv';journal=g/'2.f64';trial=sha(o/'登记.json')
    rows=lines(Path(str(trace)+'.forces'))
    first,last=map(int,(min(indices),max(indices)))
    begin=sum(int(z['steps'])for z in rows if 0<=int(z['index'])<first)
    end=sum(int(z['steps'])for z in rows if 0<=int(z['index'])<=last)
    def get(path,cols):
        return reference_rows(v,t,path,cols,begin,end)if not sub else raw(path,cols)[begin:end]
    b=get(journal,22);q=get(Path(str(trace)+'.poses'),31)
    assert len(b)==len(q)==end-begin
    step=0;out=[]
    for r in rows:
        j=int(r['index']);n=int(r['steps'])
        if j<first or j>last:continue
        a=step;step+=n
        if j not in indices or n<100:continue
        torque=b[a:step,8:21:6].sum(1)*.001
        avg=np.cumsum(np.r_[0,torque]);w=avg[768:]-avg[:-768];k=int(np.argmax(w))
        u=a+int(b[a:step,7:20:6].max(1).argmax())
        result=[]
        for label,i in [('close',a),('power',a+k+384),('highest',u),('rest',step-1)]:
            state.qpos[:]=q[i,1:];mj.mj_kinematics(m,state)
            vals=[]
            for idx in (22,17,13):
                pt=state.xmat[26].reshape(3,3).T@(state.xpos[idx]-state.xpos[26])
                vals.append(math.degrees(math.atan2(pt[1],pt[0]))%45.)
            R=state.xmat[26].reshape(3,3).T@state.xmat[9].reshape(3,3)
            wrist=math.degrees(math.atan2(R[1,0],R[0,0]))%45.
            result.append(dict(instant=label,step=i+begin,phase=vals,relative=wrist,swivel=math.degrees(q[i,8]),
                       moment=torque[i-a],force=b[i,[19,13,7]].tolist()))
        log=dict(v=v,t=t,j=j,source=trial,torque100=w[k]/768.,movement=math.degrees(float(r['spin1'])-float(r['spin0'])),
           end=float(r['depth1']),times=result,starts=begin+a)
        out.append(log)
        print(t,j,round(log['torque100'],3),round(log['movement'],1),'w',np.round([z['relative']for z in result],2),'F2',np.round([z['phase'][1]for z in result],2))
    return out
if __name__=='__main__':
    assert __debug__
    data=[]
    for case in [('P55','C_L01',[178,193]),('P55','C_L05',[193,208,223]),('P57','C_L13',[223,238,253])]:
        data+=audit(*case)
    write(O/'P57/夹持与螺套相对方位.json',dict(controller_input=False,method=sha(Path(__file__)),samples=data))
