"""Check the 2042-local junction using frozen input poses plus small rigid perturbations.
No solver steps or controller outcomes are inferred from these static comparisons.
"""
import os,json,sys,subprocess,io
from pathlib import Path
from pathlib import Path
import tempfile,shutil,hashlib,mujoco as mj,numpy as np,pandas as pd,fcl
def model(fp):
    nv,nf=np.fromfile(fp,'<i4',count=2)
    v=np.fromfile(fp,'<f8',count=nv*3).reshape(nv,3)
    f=np.fromfile(fp,'<i4',count=nf*3).reshape(nf,3)
    b=fcl.BVHModel()
    b.beginModel(nf,nv)
    b.addSubModel(v,f)
    b.endModel()
    return fcl.CollisionObject(b),v,f
source=Path(__file__).resolve().parent
mesh=source/'../../盲扫装配/finish/socket.bin'
key=hashlib.sha256(mesh.read_bytes()).hexdigest()
assert key=='a32949f1e69be52bb66bc18832a05fee65a1e5bc82bba04f2178826316c0a1af'
with mesh.open('rb') as fp:
    seat,va,ta=model(fp);ring,vb,tb=model(fp)
    assert not fp.read(1)
request=fcl.CollisionRequest(num_max_contacts=1)

from scipy.spatial.transform import Rotation,Slerp
class Fixed:
    def __init__(self):
        self.q=np.loadtxt(source/'内缝位姿.csv',delimiter=',')
        assert self.q.shape==(9,12)
    def pose(self,i):
        row=self.q[i-(494018-7)]
        return row[:9].reshape(3,3).T,row[9:]
p=Fixed()
k=494018
R,t=p.pose(k)
x=va@R.T+t;v=x[1702];a=vb[65756];u=vb[65912]-a
u/=np.linalg.norm(u)
w=(v-a)-u@(v-a)*u
n=w/np.linalg.norm(w)
side=np.cross(n,u)
def grid():
    for q in range(k-7,k+1):
        A,s=p.pose(q);B,h=p.pose(q+1)
        K=Slerp([0.,1.],Rotation.from_matrix(np.stack([A,B])))
        for i in np.arange(48)/48.:
            yield 'path',q-k+i,0.,K(i).as_matrix(),(1.-i)*s+i*h
    for i in [-1e-5,-1e-6,0.,1e-6,1e-5]:
        yield 'touch',0.,i,R,t-w+i*n
    for i in np.linspace(-.000002,.000002,65):
        for j in np.linspace(-.0005,.0045,49):
            yield 'fine',i,j,R,t-w+i*side+j*n
    for i in np.linspace(-.01,.01,81):
        for j in np.linspace(-.004,.004,21):
            yield 'ridge',i,j,R,t-w+i*side+j*n
records=list(grid())
inputs=np.array([np.r_[a.T.ravel(),s]for _,_,_,a,s in records])
stream=io.StringIO()
np.savetxt(stream,inputs,fmt='%.17g')
def probe(k):
    sdk=Path(mj.__file__).parent/'include'
    with tempfile.TemporaryDirectory() as root:
        binary=Path(root)/'probe'
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffp-contract=off',
                '-I',str(sdk),'-I',str(source/k),str(source/'ridgetest.cpp'),'-o',str(binary)],check=True)
        data=subprocess.check_output([str(binary),str(mesh)],input=stream.getvalue().encode())
    return pd.read_csv(io.BytesIO(data))
u,vv=probe('修复版'),probe('双修复')
assert len(u)==len(records) and (u.proper==vv.proper).all()
r=pd.DataFrame([q[:3]for q in records],columns=['case','transverse','normal'])
r['proper']=u.proper
r['old']=u.gap;r['new']=vv.gap
r['kind']=vv.kind;r['a']=vv.a;r['b']=vv.b;r['contacts']=vv.points;r['bridge']=vv.bridges
hits=[]
for group,x,y,R,t in records:
    seat.setTransform(fcl.Transform(R,t))
    hits.append(int(fcl.collide(seat,ring,request,fcl.CollisionResult())>0))
r['fcl']=hits
for name,q in r.groupby('case'):
    print(name,len(q),'proper',sum(q.proper>0),'fcl',q.fcl.sum(),'before miss',sum((q.proper>0)&(q.old>1e-7)),
        'after miss',sum((q.proper>0)&(q.new>1e-7)),'added',sum(q.bridge>0),'extra',sum((q.new< -1e-7)&(q.fcl==0)),'fcldiff',sum((q.proper>0)!=(q.fcl>0)))
print(r[r.case=='touch'].to_csv(index=False))
expected=pd.read_csv(source/'内缝对照.csv')
assert len(r)==5275 and len(r)==len(expected)
assert (r.proper>0).sum()==5054
assert ((r.proper>0)&(r.old>1e-7)).sum()==290
assert ((r.proper>0)&(r.new>1e-7)).sum()==0
assert ((r.new< -1e-7)&(r.fcl==0)).sum()==0
assert ((r.proper>0)!=(r.fcl>0)).sum()==0
assert np.allclose(r.new,expected.new,atol=1e-9,rtol=1e-12)
print('5275 项已核对')
if len(sys.argv)>1:
    with Path(sys.argv[1]).open('x',encoding='utf-8') as f:r.to_csv(f,index=False)
