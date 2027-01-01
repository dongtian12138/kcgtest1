"""Compare two unscored, same-start options for the open returns.
Angle is the relative collar joint. Exclude every grip or partial-open
action when calculating unheld rotation. Track the connector body alone
for feed. The approved release still comes from the native full run."""
from 进度 import *
from 接触扇区 import get
from scipy.spatial.transform import Rotation
def check():
    base=O/'P73';t='C_L15'
    block='同抓/guided_feed/carry_entry/C_L15_28_63';root=D/'P73'/block
    path=base/(block+'.json');reg=read(root/'登记.json');r=read(path)
    assert reg==r['entry']and not r['scored']and not r['alerts'] and not r['fixture']
    assert r['receipt']==sha(root/'记录/receipt.json')
    same=D/'P73/试段/guided_feed/C_L15_13_43/记录/trace.csv.at_28'
    assert sha(same)==reg['signals']['finish/trajectory.csv.at_28']
    prior=read(base/'四次初握.json');assert not prior['formal']
    old=[r for r in prior['data']if int(r['op'])>=28]
    m=paths('P73',t)[0];s=np.array(read(m/'pickup/parameters.json')['socket'])[:3,:3]
    src=root/'记录';q=get('P73',src/'trace.csv.poses',31);f=get('P73',src/'2.f64',22);h=get('P73',src/'thread.f64',18)
    assert len(q)==len(f)==len(h)==r['steps']and abs(h[-1,16]-r['depth'])<1e-9
    n=0;new=[]
    for a in lines(src/'trace.csv.forces'):
        i=n;n+=int(a['steps']);v=s.T@Rotation.from_quat(np.roll(q[n-1,25:29],-1)).as_matrix()[:,2]
        new.append(dict(op=int(a['index']),drive=int(a['act'])==6,
            angle=math.degrees(float(a['spin1'])-float(a['spin0'])),depth=h[n-1,16],
            thread=h[n-1,9],body_delta_mm=float(a['depth1'])-float(a['depth0']),
            tilt=np.degrees(np.arctan2(np.linalg.norm(v[:2]),v[2])),
            free=bool(not f[i:n,[7,13,19]].any()),fingers=f[i:n,[19,13,7]].max(0).tolist()))
    assert n==len(h)and len(old)==len(new) and [x['op']for x in old]==[x['op']for x in new]
    def window(rows):
        a=[]
        for j in (28,43,58):
            d=next(x for x in rows if x['op']==j)
            w=[x for x in rows if j<=x['op']<j+15]
            a.append(dict(j=j,drive_deg=d['angle'],after_open_mm=w[5]['depth'],after_open_deg=w[5]['tilt'],
                initial_drive_mm=d['body_delta_mm'],retreat_mm=d['depth']-w[5]['depth'],
                movement_without_fingers_deg=sum(x['angle']for x in w if x['free']),
                free_actions=[x['op'] for x in w if x['free']],last=w[-1]['op']))
        return a
    before,after=window(old),window(new)
    evidence=dict(graded=False,paired_start=sha(same),earlier=sha(base/'四次初握.json'),
       source=sha(Path(__file__)),pilot=sha(path),controller=reg['program']['program'],
       positions=hashlib.sha256(q.tobytes()).hexdigest(),fingers=hashlib.sha256(f.tobytes()).hexdigest(),
       thread=hashlib.sha256(h.tobytes()).hexdigest(),normal=before,full_arc=after,
       at63=[old[-1]['depth'],new[-1]['depth']],peak_N=[max(max(x['fingers_N'if 'fingers_N'in x else 'fingers'])for x in z)for z in [old,new]])
    write(base/'早期抓持角程.json',evidence)
    for b,a in zip(before,after):
        print(b['j'],np.round([w[k]for w in (b,a)for k in ('drive_deg','after_open_mm','after_open_deg','movement_without_fingers_deg')],4))
    print('peak',evidence['peak_N'])
if __name__=='__main__':assert __debug__;check()
