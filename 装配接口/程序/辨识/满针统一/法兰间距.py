"""Independently check against the finite collision pieces including the
holes, corners, and metal tip envelope. No data is fed to the controller.
Distances in the production scene are in mm. Positive bounds are clipped
at 1 mm. Check the upper and lower bounds of every limiting pair to 0.2 nm. Use actual solver contacts separately for the entire pilot.
"""
from 松力净空 import *
import ctypes as ct
import tempfile
def access():
    sdk=Path(mj.__file__).resolve().parent
    assert mj.__version__=='3.3.7'
    source=HERE/'法兰间距.cpp'
    dest=D/('法兰取距_'+sha(source)[:16]+sha(HERE/'有限面间隙.hpp')[:16]+'.so')
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=D) as name:
            o=Path(name)/'helper.so'
            sp.run(['g++','-shared','-fPIC','-ffp-contract=off','-O3','-std=c++17','-I'+str(sdk/'include'),
                str(source),str(sdk/'libmujoco.so.3.3.7'),'-Wl,-rpath,'+str(sdk),'-o',str(o)],check=True)
            o.replace(dest)
    fun=ct.CDLL(str(dest)).distances
    I=ct.c_int;P=ct.c_void_p
    fun.argtypes=[P,P,I,P,I,P,I,P,ct.c_double,P];fun.restype=I
    return fun
def distance(m,d,u):
    plates=np.array([i for i in range(m.ngeom)if m.geom(i).name.startswith('guard_plate_')],dtype=np.int32)
    fingers=[[int(b) for b,_ in row]for row in points(m)]
    hand=np.array([[k,i]for k,b in enumerate(fingers) for i in range(m.ngeom)
                   if m.geom_bodyid[i] in b and (m.geom_contype[i]&2)],dtype=np.int32)
    assert len(plates)==256 and np.all(m.geom_bodyid[plates]==m.body('socket').id)
    assert m.body('socket').weldid[0]==0 and set(hand[:,0])=={0,1,2}
    assert (m.geom_conaffinity[plates]&2).all()
    u=np.ascontiguousarray(u,dtype=np.float64)
    assert u.ndim==2 and u.shape[1]==m.nq==30 and np.isfinite(u).all()
    R=np.zeros((len(u),3,3),float)
    count=access()(m._address,d._address,len(u),u.ctypes.data,len(plates),plates.ctypes.data,
                    len(hand),hand.ctypes.data,1.,R.ctypes.data)
    assert count>=0,count
    return R,count,len(hand)
def gauge(v,t,k,j,window=.60):
    point=D/v/k;r=point/'记录';p=paths(v,t)[0]
    z=read(O/v/(k+'.json'));s=read(point/'登记.json')
    assert not s['scored'] and not read(r/'run.json')['warnings']
    if Path(k).parts[0]=='接续试段':
        assert s['trial']==t and z['version']==v and not z['scored'] and z['registration']==sha(point/'登记.json')
        for label,width in [('trace.csv.guard',78),('trace.csv.poses',31),('2.f64',22)]:
            import hashlib
            assert hashlib.sha256(get(v,r/label,width)).hexdigest()==z['streams'][label]['sha']
    else:assert z.get('entry',z.get('plan'))==s
    model=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));data=mj.MjData(model);load(model,data,p)
    a=get(v,r/'trace.csv.guard',78);u=get(v,r/'trace.csv.poses',31);y=get(v,r/'2.f64',22)
    event=next(z for z in lines(r/'trace.csv.transfer_state') if int(z['index'])==j+1)
    trigger=int(event['hit']);assert trigger>0
    h=trigger-int(a[0,0])+round(a[0,3]*7680)-1
    left=h-768;right=h+round(7680*window)
    assert left>0 and len(u)==len(y) and right<=len(y)
    result,count,pieces=distance(model,data,u[left-1:right-1,1:])
    dist=result[:,:,0];contact=y[left:right][:,[21,15,9]]
    actual=raw(r/'digits.f32.fixture',18)
    assert not (contact[dist>1e-5]>0).any()
    inner=(actual[:,0]>=left)&(actual[:,0]<right)
    hard=actual[inner]
    if len(hard):
        assert np.all(dist[hard[:,0].astype(int)-left,2-hard[:,3].astype(int)]<=hard[:,12]+1.e-6)
    pairs=[]
    for f,idx in enumerate(dist.argmin(0)):
        a,b=map(int,result[idx,f,1:])
        pairs.append([model.geom(a).name,model.geom(b).name] if a>=0 and b>=0 else [])
    rec=dict(version=v,task=t,action=j,source=k,input=sha(point/'登记.json'),observer=sha(Path(__file__)),engine=sha(HERE/'法兰间距.cpp'),geometry=sha(HERE/'有限面间隙.hpp'),
       pilot=sha(O/v/(k+'.json')),tick=trigger,relative_steps=[left-h,right-h],mm_cap=1.,max_bracket_mm=2.e-7,checks=count,fingers=pieces,plates=256,
       signed_mm=dist.min(0).tolist(),closest_pairs=pairs,at_min_ms=((dist.argmin(0)+left-h)/7.68).tolist(),
       physical_steps=int((contact>0).any(1).sum()),geometry_steps=int((dist<0).any(1).sum()),
       before_ms=list(range(0,401,25)),history_mm=dist[768:3841:192].tolist(),scored=False)
    write(O/v/'松力轨迹'/('-'.join(Path(k).parts)+'_'+str(j)+'_有限面.json'),rec)
    print(k,rec['physical_steps'],rec['geometry_steps'],np.round(rec['signed_mm'],6),np.round(rec['at_min_ms'],2),count,flush=True)
    return rec
if __name__=='__main__': assert __debug__;gauge(*sys.argv[1:4],int(sys.argv[4]))
