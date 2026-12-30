"""Static geometry study, never called by a controller.
Translate the wrist using the arm Jacobian. Solve the three independent
four-bar closures, then find first touch with the original collision model.
Phase sweeps represent unknown arrivals of an 8-sector ring. They do NOT
correspond to rotating an engaged ring without advancing it. For capacity,
retain all current contact points, including multiple contacts per digit.
"""
from pathlib import Path
import os,sys,math,time,json,csv,argparse,warnings
import numpy as np,mujoco as mj,clarabel as cb
from scipy.sparse import csc_matrix
from scipy.spatial.transform import Rotation
from 整程 import sha,read
I=np.array([9,13,18]);E=np.array([7,16]);basis=np.eye(3)
def cross(a,b):
    return np.cross(a,b)
def norm(v):
    return np.linalg.norm(v,axis=-1)
class Geometry:
    def __init__(self,path,pose):
        self.m=m=mj.MjModel.from_binary_path(str(path/'start/live.mjb'));self.d=d=mj.MjData(m)
        with np.load(path/'start/carry.npz',allow_pickle=False)as s:mj.mj_setState(m,d,s['live'],mj.mjtState.mjSTATE_INTEGRATION)
        m.opt.timestep=1./7680.
        d.qpos[:]=pose; mj.mj_fwdPosition(m,d)
        assert [m.body(i).name for i in (9,24,25,26)]==['frozen_hand','plate','instrumented_tool','ring']
        assert np.array_equal(m.eq_data[3,:5],[0.,1.,0.,0.,0.]) and m.eq_obj1id[3]==16 and m.eq_obj2id[3]==7
        self.L=m.eq_obj1id[:3];self.U=m.eq_obj2id[:3];self.src=pose.copy()
        self.axis=d.xmat[26].reshape(3,3)[:,2].copy()
        self.aim=d.xpos[9].copy();self.orient=d.xmat[9].reshape(3,3).copy()
        self.labels={j:k for k in range(3)for j in m.jnt_bodyid[I[k]:I[k]+3]}
    def arm(self,height):
        m,d=self.m,self.d;d.qpos[:]=self.src
        target=self.aim+self.axis*height;J=np.zeros((6,m.nv))
        for k in range(8):
            mj.mj_kinematics(m,d)
            err=target-d.xpos[9];ori=Rotation.from_matrix(self.orient@d.xmat[9].reshape(3,3).T).as_rotvec()
            if norm(err)<1.e-7 and norm(ori)<1.e-9:break
            mj.mj_comPos(m,d);mj.mj_jacBody(m,d,J[:3],J[3:],9)
            dx=np.linalg.lstsq(J[:,:7],np.r_[err,ori],rcond=None)[0]
            d.qpos[:7]+=dx
        else:raise ValueError('IK')
        assert np.min(d.qpos[:7]-m.jnt_range[:7,0])>0 and np.min(m.jnt_range[:7,1]-d.qpos[:7])>0
    def close(self,q0):
        m,d=self.m,self.d;d.qpos[I]=q0
        def site(j):
            b=m.site_bodyid[j]
            return d.xpos[b]+np.einsum('nij,nj->ni',d.xmat[b].reshape(-1,3,3),m.site_pos[j])
        for k in range(7):
            mj.mj_kinematics(m,d)
            a=site(self.L);b=site(self.U);v=b-a
            if np.max(norm(v))<1.e-7:break
            l=cross(d.xaxis[I+1],a-d.xanchor[I+1])
            r=-cross(d.xaxis[I+2],b-d.xanchor[I+2])
            J=np.stack([l,r],axis=2);JT=J.transpose(0,2,1)
            delta=np.linalg.solve(JT@J,(JT@v[:,:,None]))[:,:,0]
            d.qpos[I+1]+=delta[:,0];d.qpos[I+2]+=delta[:,1]
        else:raise ValueError(('fourbar',np.max(norm(v))))
        mj.mj_fwdPosition(m,d)
        assert np.max(np.abs(d.efc_pos[:9]))<1.e-7
        gaps=np.full(3,1000.)
        other=[];rows=[]
        for c in d.contact:
            g,h=c.geom;A,B=m.geom_bodyid[c.geom]
            if A in self.labels and B==26:body,obj,sign=A,h,1.
            elif B in self.labels and A==26:body,obj,sign=B,g,-1.
            else:
                if A in range(9,24) or B in range(9,24):other.append((m.geom(g).name,m.geom(h).name))
                continue
            k=self.labels[body]
            gaps[k]=min(gaps[k],c.dist)
            rows.append((k,body,m.geom(obj).name,sign,c))
        return gaps,rows,other
    def finger(self,palm,phase,penetration=.012):
        m,d=self.m,self.d
        d.qpos[E]=np.deg2rad(palm)
        d.qpos[29]=self.src[29]+np.deg2rad(phase)
        q=self.src[I];lo=q-.055;hi=q+.051
        g,_,other=self.close(lo)
        if np.min(g)<0 or other:return None,'open_collision'
        g,_,_=self.close(hi)
        if np.max(g)>-penetration:return None,'no_closure'
        for n in range(14):
            x=(lo+hi)*.5;g,_,_=self.close(x)
            hi=np.where(g<=-penetration,x,hi);lo=np.where(g<=-penetration,lo,x)
        g,rows,other=self.close(hi)
        if other:return None,'other_geometry'
        if np.any(np.abs(g+penetration)>.0025):return None,'edge_switch'
        assert np.all(d.qpos[I]<m.jnt_range[I,1]) and np.all(d.qpos[I]>m.jnt_range[I,0])
        out=[];axis=self.axis
        for i,body,name,sign,c in rows:
            if c.dist>0.:continue
            j=I[i]
            a,b=d.xanchor[j],d.xanchor[j+1];u=d.xaxis[j]
            tip=d.site_xpos[self.L[i]];rod=d.xpos[m.jnt_bodyid[j+2]];cd=tip-rod
            gamma=-(u@cross(tip-a,cd))/(u@cross(tip-b,cd))
            point=c.pos
            velocity=cross(u,point-a)
            if body==m.jnt_bodyid[j+1]:velocity+=gamma*cross(u,point-b)
            if body==m.jnt_bodyid[j+2]:
                mult=u@cross(cd,cross(u,b-a)+(1.+gamma)*cross(u,tip-b))/(cd@cd)
                velocity=mult*cross(u,point-rod)
            spin=cross(axis,point-d.xpos[26])*.001
            swivel=cross(d.xaxis[7 if i==0 else 16],point-d.xanchor[7 if i==0 else 16])*.001 if i!=1 else np.zeros(3)
            assert c.dim==3 and c.friction[0]==c.friction[1]
            out.append((i,name,sign*c.frame[:3].copy(),c.friction[0],velocity*.001,swivel,spin,float(c.dist),float((point-d.xpos[26])@axis)))
        return out,'ok'
def bound(rows,axis,limit,credit=.004045319046628558,balance=False):
    # A static upper envelope, even allowing slip in any tangential direction.
    # Retain shared palm drive, 3 separate output torques and resultant norms.
    m=len(rows);n=3*m
    obj=np.zeros(n);D=np.zeros((4,n));F=np.zeros((3,3,n));A=[];rhs=[];cones=[]
    def add(a,y,c):
        A.extend(-a);rhs.extend(y);cones.append(c)
    for j,(i,name,N,mu,Q,S,T,g,z) in enumerate(rows):
        b=slice(j*3,j*3+3);D[i,b]=Q;D[3,b]=S;F[i,:,b]=np.eye(3)
        obj[b]=T+credit*axis
        tangent=cross(N,basis[np.argmin(abs(N))]);tangent/=norm(tangent)
        L=np.zeros((3,n));L[:,b]=np.stack([mu*N,tangent,cross(N,tangent)])
        add(L,np.zeros(3),cb.SecondOrderConeT(3))
    for f in F:add(np.vstack([np.zeros(n),f]),[limit,0,0,0],cb.SecondOrderConeT(4))
    add(np.vstack([D,-D]),[3.888]*3+[1.]+[3.888]*3+[1.],cb.NonnegativeConeT(8))
    if balance:
        x=cross(axis,basis[np.argmin(abs(axis))]);x/=norm(x)
        add(np.stack([x,cross(axis,x)])@F.sum(axis=0),[0.,0.],cb.ZeroConeT(2))
    settings=cb.DefaultSettings();settings.verbose=False;settings.max_threads=1
    B=np.array(A);b=np.array(rhs)
    s=cb.DefaultSolver(csc_matrix((n,n)),-obj,csc_matrix(B),b,cones,settings).solve()
    if str(s.status)not in ('Solved','AlmostSolved'):return None
    f=np.array(s.x)
    err=max(norm(F@f).max()-limit,np.max(abs(D@f)-np.array([3.888]*3+[1.])),
            np.max(np.abs(B.T@np.array(s.z)-obj)))
    for j,(_,_,N,mu,*_)in enumerate(rows):
        v=f[j*3:j*3+3];err=max(err,float(norm(v-(v@N)*N)-mu*(v@N)))
    if balance:err=max(err,norm((F@f).sum(axis=0)@np.stack([x,cross(axis,x)]).T))
    if err>5.e-5 or abs(s.obj_val-s.obj_val_dual)>1.e-5:return None
    return -float(s.obj_val_dual)
def scan(trial,poses,target,quick):
    pose=np.memmap(poses/'trace.csv.poses','<f8','r',shape=((poses/'trace.csv.poses').stat().st_size//248,31))
    n=8192;assert len(pose)>n
    state=pose[n-1,1:].copy();g=Geometry(trial,state)
    target.mkdir(exist_ok=True,parents=True)
    props=dict(name=trial.name,pose=n,source=sha(trial/'start/live.mjb'),state=state.tolist(),code=sha(Path(__file__)),model=mj.__version__,solver=cb.__version__,mode='frozen flexion, static capacity, not reachable motion')
    (target/(trial.name+'.json')).write_text(json.dumps(props,indent=1))
    with (target/(trial.name+'.csv')).open('w')as fp:
        writer=csv.writer(fp);writer.writerow(['palm_deg','down_mm','initial_phase_deg','result','points','faces','max15','max26','max30','balanced26','min_z','max_z'])
        for height in ([0,4.5,8.]if quick else [0.,2.,4.5,6.5,8.,9.5,11.]):
            g.arm(height);t=time.time()
            for palm in ([60,70]if quick else [55.,58.,60.,62.,65.,70.,75.]):
                for phase in np.arange(0.,45.,7.5 if quick else 1.5):
                    a,why=g.finger(palm,phase)
                    row=[palm,height,phase,why]
                    if a:
                        row.extend([len(a),' '.join(sorted(set(str(r[0]+1)+'/'+r[1] for r in a)))])
                        row.extend(bound(a,g.axis,v)for v in [15.,26.2,30.])
                        row.extend([bound(a,g.axis,26.2,balance=True),min(i[-1]for i in a),max(i[-1]for i in a)])
                    writer.writerow(row)
            fp.flush();print(trial.name,height,round(time.time()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['trial','poses','target']:p.add_argument(k,type=Path)
    p.add_argument('--quick',action='store_true');a=p.parse_args()
    if not __debug__:raise SystemExit('run with SHA and kinematic checks enabled')
    scan(a.trial,a.poses,a.target,a.quick)
