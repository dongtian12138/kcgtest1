"""Read back a registered arm/hand mount and exercise both sides of each
interface. No robot surfaces or CAD coordinate arrays in the public report."""
from pathlib import Path
import numpy as np,os,sys,argparse,hashlib,json,gzip,base64
from scipy.spatial.transform import Rotation
from 硬件 import read,sha
from 出线复核 import packet,read_column

def save(p,q):
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_suffix('.part');t.write_text(json.dumps(q,indent=1,ensure_ascii=False,allow_nan=False)+'\n');t.replace(p)
def geo(d):
    mount=packet(d/'腕座.js','J35_WRIST');g=gzip.decompress(base64.b64decode(mount['geom']))
    layers={h['name']:np.frombuffer(g,dtype='<f4',offset=h['offset'],count=h['triangles']*9).reshape(-1,3,3).astype(float)for h in mount['layers']}
    return layers,mount
def test(d,ev):
    import fcl
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    groups,wrist=geo(d)
    info=read(ev/'腕部安装.json')
    assert sha(d/'腕座.js')==info['display']and info['relative_dofs']==0
    src=packet(d/'硬件.js','K_GEOMETRY')
    buf=gzip.decompress(base64.b64decode(src['geom']))
    def obj(ix):
        h=src['shapes'][ix];nv=h['n']
        p=np.frombuffer(buf,'<u2',3*nv,h['vo']).reshape(-1,3)*h['ds']+h['lo']
        t=np.frombuffer(buf,'<u2'if nv<65536 else'<u4',3*h['tri'],h['fo']).reshape(-1,3)
        assert h['name']==('handbase_link'if ix==8 else'iiwa_link_7')
        p=p.astype('<f4')
        if ix==8:
            a=np.frombuffer(base64.b64decode(wrist['seat']),'<f4').reshape(-1,4)
            assert hashlib.sha256(a.tobytes()).hexdigest()==info['precision_sha']
            h=a[:,0].astype(int);assert np.max(abs(p[h]-a[:,1:]))<.002
            p[h]=a[:,1:]
        return p[t].astype(float)
    a=obj(7)-np.array([0.,0.,wrist['joint_mm']]);p=obj(8)
    u=groups['housing'];v=groups['coupler'];plate=groups['plate']
    p=p[p[:,:,2].min(1)<79.]
    assert abs(a[:,:,2].max())<1.e-5
    def face(V):
        match=V[np.all(np.abs(V[:,:,2])<1.e-5,axis=1)]
        tiles=[Polygon(row[:,:2])for row in match]
        return unary_union([t for t in tiles if t.is_valid and t.area>.00001])
    area=face(a).intersection(face(u)).area
    assert area>300.,area
    def shape(v):
        m=fcl.BVHModel();U=np.ascontiguousarray(v.reshape(-1,3),'d');T=np.arange(len(U),dtype='i').reshape(-1,3)
        m.beginModel(len(T),len(U));m.addSubModel(U,T);m.endModel()
        return fcl.CollisionObject(m)
    def separate(base,tip,tol=.001):
        A=shape(base);B=shape(tip);v=[]
        for delta in [-tol,0.,tol]:
            B.setTranslation(np.array([0.,0.,delta]))
            res=fcl.CollisionResult()
            k=fcl.collide(A,B,fcl.CollisionRequest(num_max_contacts=8,enable_contact=True),res)
            dist=None
            if not k:dist=float(fcl.distance(A,B,fcl.DistanceRequest(),fcl.DistanceResult()))
            v.append(dict(increase_mm=delta,intersects=bool(k),gap_mm=dist))
        assert v[0]['intersects'] and not v[2]['intersects'] and v[2]['gap_mm']>1.e-8,v
        assert v[1]['intersects'] or 0.<=v[1]['gap_mm']<=1.e-8,v
        return v
    arm=separate(a,u);flange=separate(plate,v)
    fingers=[]
    # Independent checks on the three individual raised seats. No
    # single accidental tangency can pass these three tests.
    for j in range(3):
        def select(q):
            c=q.mean(1);phi=np.arctan2(c[:,1],c[:,0])
            return q[(np.rint((phi-np.pi/2)/(2*np.pi/3)).astype(int)%3)==j]
        fingers.append(separate(select(v),select(p)))
    record=dict(arm_face_shared_mm2=area,flange=arm,plate=flange,seats=fingers,
        wrist_file=sha(d/'腕座.js'),arm_hand_file=sha(d/'硬件.js'),script=sha(Path(__file__)),
        channel_axis='arm and tool each use wrist +Z, mm. Each test at -1 um, contact to 1e-8 mm, +1 um.',
        scope='Triangle contact checks of local display geometry; not as-built tolerance or mass validation.')
    save(ev/'腕部贴合.json',record);print('verified arm joint and all 3 sectors',round(area,4),'mm2',flush=True)

def box_bound(q,lo,hi):
    A=np.minimum(q[:,:-1],q[:,1:]);B=np.maximum(q[:,:-1],q[:,1:])
    u=np.maximum(0,np.maximum(A-hi,lo-B))
    return np.linalg.norm(u,axis=2)
def inspect(d,ev,tag):
    w=packet(d/(tag+'.js'),'K_FRAME')
    r=w['data'];n=r['n'];assert r['id']==tag
    stamp=read(ev/'导帧'/(tag+'.json'));assert stamp['payload']==sha(d/(tag+'.js'))
    clip=gzip.decompress(base64.b64decode(w['clip']))
    assert len(clip)==n*1060
    z=np.cumsum(read_column(clip,356,n,348*n,2,'<i2'),axis=0,dtype='<i2')
    def poses(i):
        p=z[:,7*i:7*i+3]/20.
        q=Rotation.from_quat(z[:,7*i+3:7*i+7]/32766.)
        return p,q
    base,R=poses(7);hand,U=poses(8)
    nominal=(base+45.*R.as_matrix()[:,:,2])
    err=np.linalg.norm(hand-nominal,axis=1);angle=(U.inv()*R).magnitude()
    assert err.max()<.095 and angle.max()<.00016
    exact=hand-45.*U.as_matrix()[:,:,2]
    end=exact+45.*U.as_matrix()[:,:,2]
    assert abs(hand-end).max()<1.e-10
    layers,mount=geo(d);shell=np.concatenate(list(layers.values()))
    xyz=z[:,161:260].reshape(n,33,3)/20.
    local=(xyz-hand[:,None])@U.as_matrix()
    # Enclosing boxes are intentionally separate for the mounting
    # plate, housing and camera beam. The lead fan uses radius 8.2.
    profile=np.r_[8.2,8.2,np.full(30,3.5)]
    gaps=[]
    for k,v in layers.items():
        gaps.append((k,float(np.min(box_bound(local,v.min((0,1)),v.max((0,1)))-profile))))
    optics=np.array(r['markers'][1]).reshape(4,4)
    assert np.max(abs(optics[:3,3]-[-150.,0.,60.]))<1.e-7
    rim=np.array([(optics@np.array([24.,0.,zz,1.]))[:3]for zz in [-20.,-10.]])
    gaps.append(('bracket',float(np.min(box_bound(local,np.array([rim[:,0].min(),-6.,rim[:,2].min()]),np.array([-79.5,6.,65.]))-profile))))
    a=read(ev/'整程'/(tag+'.json'))
    record=dict(name=tag,model=a['model'],source=stamp['payload'],wrist=sha(d/'腕座.js'),program=sha(Path(__file__)),
        frames=n,hz=24,unconstrained_decoded_error_mm=err.max(),angle_error_rad=angle.max(),rigid_error_mm=float(abs(end-hand).max()),
        fixed_alignment_mm=45.,cable_box_lower_mm=dict(gaps),sampled_min_lower_mm=min(x[1]for x in gaps),
        scope='24 Hz display poses only. No change to integration, declared inertia or collision response.')
    save(ev/'手臂安装'/(tag+'.json'),record)
    print(tag,n,round(float(err.max()),6),round(record['sampled_min_lower_mm'],4),flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('enable checks')
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('viewer',type=Path);a.add_argument('ev',type=Path)
    a.add_argument('--case');a.add_argument('--all',action='store_true')
    opt=a.parse_args();d=opt.viewer/'回放数据'
    if opt.case:inspect(d,opt.ev,opt.case)
    else:
        test(d,opt.ev)
        if opt.all:
            for f in sorted((opt.ev/'显示回读').glob('*.json')):inspect(d,opt.ev,f.stem)
