"""Re-read separation episodes. Raw force windows, rim envelopes and
coaxial clearances are different observables; no angle or dwell filter."""
import numpy as np
import argparse,hashlib,csv,json,math
from pathlib import Path
base=Path(__file__).resolve().parents[1];V=base/'验证'
def sha(f):
 with f.open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(f):return json.loads(f.read_text())
def out(f,rows):
 with f.open('w',encoding='utf-8-sig',newline='')as h:
    w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def bounds(mask):return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
def rim(v,m):
    D,x,u=v[1],v[2],v[20];w,a,b,c=v[79:83]
    z=np.array([2*(a*c-w*b),2*(b*c+w*a),1-2*(a*a+b*b)])
    t=math.cos(u);s=math.sin(u)
    # R_body @ Rz(-spin) for the rotating group.
    n=z@np.array([[t,s,0],[-s,t,0],[0,0,1.]])
    assert min(v[2]+1.5494, z[2])>0
    low=min((m[k+'_v']@z).min()for k in ('core','band','snap_ring','rear_stop'))
    aft=min((m[k+'_v']@n).min()+x*z[2]for k in ('nut','rear_collar'))
    return low-D,aft-D
def check(k,hz,m):
    source=V/f'三维/{k}_{hz}.npz';p=V/f'三维/{k}_{hz}_读数.json'
    a=np.load(source,allow_pickle=False)['trace'];q=read(p)
    rev=q['start_reverse_step'];x=a[rev:];theta=np.degrees(a[rev-1,3]-x[:,3])
    rec=[]
    for j,name in [(6,'牙面'),(11,'后坡'),(19,'导向'),(7,'止口')]:
        for n,(u,b) in enumerate(bounds(x[:,j]>0)):
            z=x[u:b]
            rec.append(dict(k=k,hz=hz,channel=name,number=n+1,start_s=z[0,0],end_s=z[-1,0],
                span_ms=1000.*len(z)/hz,rev_start_deg=theta[u],rev_end_deg=theta[b-1],D_at_first_mm=z[0,1],
                max_force_N=max(z[:,j]),normal_impulse_mNs=1000.*sum(z[:,j])/hz,peak_guide_N=max(z[:,19]),
                positive_thread_steps=int(sum(z[:,6]>0)),positive_cam_steps=int(sum(z[:,11]>0)),max_tilt_deg=np.degrees(max(z[:,18]))))
    threads=[i for i in rec if i['channel']=='牙面']
    ramp=[]
    for r in q['loaded_rear']+q['after_thread']:
        span=a[int(r['first_step']):int(r['last_step'])+1];t=span[:,6]>0;c=span[:,11]>1e-5
        ramp.append(dict(k=k,hz=hz,clock_id=int(r['cw_index']),start_deg=r['from_deg'],end_deg=r['to_deg'],
            on_ramp_ms=1000*sum(c)/hz,also_thread_ms=1000*sum(c&t)/hz,peak_cam_N=max(span[c,11]),
            maximum_thread_during_cam_N=max(span[c,6]),peak_during_cam_Nm=max(-span[c,5]),
            rear_peak_while_threaded_Nm=max(-span[c&t,5],default=0.)))
    release=V/'退出'/f'{k}_{hz}_续拔.npz';s=read(release.with_suffix('.json'))
    later=np.load(release,allow_pickle=False)['trace']
    assert sha(V/f'退出/起点/{k}_{hz}_末.npz')==s['origin']
    assert sha(base/'检验/退牙复查.py')==s['script']
    assert np.load(V/f'退出/起点/{k}_{hz}_末.npz',allow_pickle=False)['main_sha'].item()==sha(source)
    assert hashlib.sha256(later.tobytes()).hexdigest()==s['trace_sha']
    assert abs(later[0,0]-a[-1,0]-1/hz)<1.e-8
    assert not later[:,5].any()
    low0=ri,rs=rim(a[-1],m);low1=rim(later[-1],m)
    first=np.flatnonzero((x[:,1]<=0)&(x[:,1]-x[:,2]<=0))
    bound=-a[-1,1]-24.*math.sin(a[-1,18])
    assert min(low0)>bound-1.e-6 and min(low1)>=s['end_bound_mm']-1.e-6
    eligible=lambda f,r:bool(min(r)>0. and np.all(f[[6,7,8,19]]==0.))
    info=dict(case=k,hz=hz,end_s=a[-1,0],last_thread_deg=q['last_thread_deg'],last_thread_begin_s=threads[-1]['start_s'],
       last_thread_group_peak_N=threads[-1]['max_force_N'],last_thread_duration_ms=threads[-1]['span_ms'],
       final_D_mm=a[-1,1],end_S_mm=q['final_sleeve_mm'],end_tilt_deg=np.degrees(a[-1,18]),guide_at_end_N=a[-1,19],
       guide_peak_N=max(a[:,19]),max_tilt_deg=np.degrees(max(a[:,18])),ends_center_crossed=q['exited'],body_low_mm=ri,nut_low_mm=rs,conservative_min_mm=bound,
       whole_rim_and_no_load_at_end=eligible(a[-1],low0),extra_end_D_mm=later[-1,1],extra_tilt_deg=np.degrees(later[-1,18]),extra_min_mm=min(low1),
       extra_guide_N=later[-1,19],extra_whole_rim_and_no_load=eligible(later[-1],low1),extra_first_certified_s=s['first_staying_free_s'])
    return rec,ramp,info
def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    with np.load(base/'模型/表面/J599_contact.npz',allow_pickle=False)as mesh:
        m={k:mesh[k]for k in mesh.files if k.endswith('_v')}
    rec=[];slopes=[];tot=[];br=[]
    for k,hz in [('A',3840),('A',7680),('A',15360),('B',7680),('C',7680)]:
        r,a,t=check(k,hz,m);rec+=r;slopes+=a;tot.append(t)
    f=V/'退出/起点/A_3840_8.75.npz';e=np.load(f,allow_pickle=False)
    for hz in [3840,7680,15360]:
        u=V/'退出'/f'A_{hz}_同起点.npz';o=read(u.with_suffix('.json'))
        x=np.load(u,allow_pickle=False)['trace']
        assert o['origin']==sha(f) and o['script']==sha(base/'检验/退牙复查.py')
        assert hashlib.sha256(x.tobytes()).hexdigest()==o['trace_sha']
        if hz==3840:assert np.array_equal(x,e['trace_ref'])
        br.append({k:v for k,v in o.items()if k!='recontacts'})
    out(dest/'同起点步长.csv',br);out(dest/'阳性载荷区间.csv',rec);out(dest/'坡面与牙面.csv',slopes);out(dest/'端面与退出.csv',tot)
    print('Positive intervals',len(rec),'ramp fragments',len(slopes),'centre / whole rim / after continuation')
    for r in tot:print(r['case'],r['hz'],r['ends_center_crossed'],r['whole_rim_and_no_load_at_end'],r['extra_whole_rim_and_no_load'])
if __name__=='__main__':
 if not __debug__:raise RuntimeError('assertions required')
 p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True)
 main(p.parse_args().dest)
