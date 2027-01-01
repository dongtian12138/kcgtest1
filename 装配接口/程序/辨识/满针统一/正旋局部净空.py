"""Unscored CAD reconstruction of the first loaded drive. Restrict every
measurement to the registered action. Useful for a collision margin that
gets hidden by an even smaller later one."""
from 进度 import *
from 接触扇区 import get
from 法兰间距 import mj,load,distance
def evaluate(v,t,s,j=178):
    m=cmodel(v);sys.path[:0]=[str(m/'finish'),str(m)]
    from clear import transforms,check_shell,roster
    base=D/v/s;d=base/'记录';p=paths(v,t)[0]
    reg=read(base/'登记.json')
    assert reg['case']==t and reg['start']==j and not reg['scored']
    row=lines(d/'trace.csv.forces')[0]
    assert int(row['index'])==j and int(row['act'])==6
    n=int(row['steps']);q=get(v,d/'trace.csv.poses',31)[:n];b=get(v,d/'2.f64',22)[:n]
    assert len(q)==len(b)==n and np.max(abs(q[:,0]-b[:,0]))<1e-7
    model=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));state=mj.MjData(model);load(model,state,p)
    R,count,pieces=distance(model,state,q[:,1:]);dist=R[:,:,0];finger=dist.min(0).argmin();i=dist[:,finger].argmin()
    ids=tuple(roster.index(k)for k in ('f1Link3','f2Link2','f3Link3'))
    arm=read(p/'pickup/parameters.json')
    # Narrow exact CAD window, in addition to the full collision-mesh pass.
    fragment=q[max(0,i-1920):i+1921]
    f=check_shell(transforms(fragment),arm,fragment[:,0],scope=ids,resolution=.005)
    t0=q[i,0]
    g=get(v,d/'trace.csv.guard',78)
    x=g[g[:,1]==j]
    k=max(0,int(i//32)-1);duty=x[min(len(x)-1,k)]
    brief=dict(ver=v,case=t,diagnostic=True,trial=s,n=n,pose=hashlib.sha256(q).hexdigest(),ledger=sha(base/'登记.json'),
         sweep_clip=1.,min_finite_mm=dist.min(0).tolist(),tick=int(i),finger=int(finger+1),time=float(t0),
         age=float(t0)-float(row['t0']),measured_encoder=duty[25:31].tolist(),
         measured_F_N=duty[31:34].tolist(),wrist_Nmm=duty[34:37].tolist(),angle_deg=float(np.rad2deg(q[i,30]-q[0,30])),
         lower_at_closest=min(a['lower_mm']for a in f.values()),region=f,reader=sha(Path(__file__)))
    write(O/v/'正旋近点'/('-'.join(s.split('/'))+'.json'),json.loads(json.dumps(brief,default=lambda x:x.item())))
    print(v,t,s.split('/')[1],np.round(brief['min_finite_mm'],4),round(brief['age'],3),np.round(brief['measured_encoder'],4),np.round(brief['measured_F_N'],3))
if __name__=='__main__':assert __debug__;evaluate(*sys.argv[1:4])
