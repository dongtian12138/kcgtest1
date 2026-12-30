"""Rank torque changes directly from held-input, full-rate 3D bench records.
The comparison is agnostic to both the cam period and the number of expected
events. Original velocity intervals are checked and reported without relabeling.
"""
from pathlib import Path
from scipy.signal import find_peaks,peak_widths
import os,numpy as np,json,csv,argparse,hashlib
from 整圈转动 import home,read,bouts,plan,sha
def checksum(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()
def save(p,items):
    with p.open('w',encoding='utf-8-sig')as fp:
        w=csv.DictWriter(fp,fieldnames=list(items[0]),lineterminator='\n')
        w.writeheader();w.writerows(items)
def velocity(raw,meta,first,end,free,sign,tag):
    rate=meta['rate_rad_s'];hz=meta['hz']
    out=[]
    for limit in [.025,.05,.10,.20]:
        for ms in [5.,10.,20.,40.]:
            ids=bouts(raw,limit,ms,hz,rate,sign,first,end,free)
            active=[e for e in ids if e['kind']=='行程中']
            # Use only the time series of the shoulder, never cut off the
            # original run when it first seats and then rebounds.
            n_stop=0
            for e in active:
                i,j=[round(e[k]*hz)for k in ('start_s','end_s')]
                if sign>0 and min(raw[i:j,3])>0:n_stop+=1
            if limit==.05 and ms==10:
                original=meta['tighten'if sign>0 else'loosen']
                assert [e['start_s']for e in ids]==[e['start_s']for e in original['events']]
                assert original['in_travel']==len(active)-n_stop and original['on_stop']==n_stop
            out.append(dict(source=tag,direction=sign,speed_fraction=limit,min_duration_ms=ms,
                during_travel=len(active)-n_stop,seated_intervals=n_stop,starts_deg=' '.join('%.5f'%e['deg']for e in active),
                durations_ms=' '.join('%.6f'%e['duration_ms']for e in active)))
    return out
def slopes(y,hz,width):
    # Difference of two ADJACENT means on the same clock. Interpolation
    # accounts for the two fractional boundary samples of a square window.
    w=hz*width/1000.;k=int(np.ceil(w));x=np.arange(len(y)+1)
    c=np.r_[0.,np.cumsum(y)];j=np.arange(k,len(y)+1-k)
    delta=(2*c[j]-np.interp(j-w,x,c)-np.interp(j+w,x,c))/w
    return j,delta
def events(a,hz,tag,s,first,last):
    z=a[first:last];u=s*z[:,5]
    positions=np.degrees(s*(z[:,3]-a[first-1,3]));rows=[];tips=[]
    for ms in [2.,5.,10.,20.,40.]:
        j,d=slopes(u,hz,ms)
        idx=find_peaks(d,distance=int(np.ceil(2.*ms*hz/1000)),height=0.)[0]
        rank=idx[np.argsort(-d[idx],kind='stable')[:12]]
        for place,k in enumerate(rank):
            i=int(j[k]);w=int(np.ceil(ms*hz/1000))
            stretch=z[i-w:i+w]
            rows.append(dict(source=tag,direction=s,ms=ms,rank=place+1,time_s=z[i-1,0],angle_deg=positions[i-1],
                drop_Nm=d[k],low_speed_rad_s=min(abs(stretch[:,4])),peak_speed_rad_s=max(abs(stretch[:,4])),
                mean_bearing_N=np.mean(stretch[:,12]),mean_seal_N=np.mean(stretch[:,13]),mean_thread_N=np.mean(stretch[:,6]),
                net_motion_deg=positions[i+w-1]-positions[i-w]))
        # Also retain broad peaks in the actual resistance. A release impulse
        # is not necessarily a high quasi-static resisting torque or vice versa.
        w=max(1,int(np.rint(ms*hz/1000.)))
        t=np.r_[0.,np.cumsum(u)];y=(t[w:]-t[:-w])/w
        pk,p=find_peaks(y,distance=2*w,prominence=0.)
        if not len(pk):continue
        width=peak_widths(y,pk,rel_height=.5)[0]*1000./hz
        for place,k in enumerate(np.argsort(-p['prominences'],kind='stable')[:12]):
            i=int(pk[k]+w//2)
            tips.append(dict(source=tag,direction=s,nominal_ms=ms,points=w,rank=place+1,peak_s=z[i,0],
                             angle_deg=positions[i],resistance_Nm=y[pk[k]],prominence_Nm=p['prominences'][k],width_ms=width[k]))
    return rows,tips
def examine(report,payload,label,dest):
    m=read(report);hz=m['hz'];raw=np.load(payload,mmap_mode='r',allow_pickle=False)
    if not (raw.shape==(m['steps'],40)and checksum(raw)==m['record_sha']):raise ValueError('raw identity')
    assert m['cycle_ok'] and abs(raw[-1,0]-len(raw)/hz)<1.e-7
    T,t,u=plan(m['rate_rad_s'],1000*m['stiffness_Nm_rad'],1000*m['damping_Nms_rad'],m['travel_rad'],m['force_N'])
    assert checksum(u)==m['input_sha256']and T+.77==m['reverse_start_s']
    off=round(m['last_possible_thread_s']*hz)
    assert abs(raw[off,0]-m['mesh_free_by_s'])<1.e-7 and np.all(raw[off:,6]==0.)
    shoulder=np.where(raw[:,7]>0.)[0][0];assert raw[shoulder,0]==m['first_shoulder_s']
    signed=np.c_[raw[:,4],raw[:,3],raw[:,5]*1000,raw[:,7]]
    dips=[];rapid=[];broad=[]
    for s,begin,end,stop in [(1,round(.19*hz),round((T+.19)*hz),round((T+.19)*hz)),(-1,round((T+.77)*hz),len(raw),off)]:
        dips.extend(velocity(signed,m,begin,end,stop,s,label))
        a,b=events(raw,hz,label,s,begin,shoulder if s>0 else stop)
        rapid.extend(a);broad.extend(b)
    dest.mkdir(exist_ok=True,parents=True)
    for key,data in [('原判敏感性',dips),('阻力下降',rapid),('阻力突出度',broad)]:save(dest/(label+'_'+key+'.csv'),data)
    summary=dict(source=label,record_sha=m['record_sha'],report=sha(report),fixture=m['input_sha256'],frequency=hz,
        variant=m['model'],counterfactual=m.get('counterfactual'),tighten=m['tighten']['in_travel'],loosen=m['loosen']['in_travel'],
        shoulder_start_s=m['first_shoulder_s'],mesh_clear_s=m['mesh_free_by_s'],travel_deg=m['contact_to_clear_deg'],
        limit_sweep=len(dips),reversal_checks=int(np.sum(raw[:,4]>0)),metric='two adjacent means, no amplitude cutoff')
    (dest/(label+'.json')).write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(label,summary['tighten'],summary['loosen'],[(round(x['angle_deg'],2),round(x['drop_Nm'],4)) for x in rapid if x['ms']==10. and x['direction']==-1 and x['rank']<=6],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('raw',type=Path)
    p.add_argument('--dest',type=Path,default=home/'验证/平衡/阻力复核')
    x=p.parse_args();src=list(sorted(x.folder.rglob('*_free_*.json')));assert src
    for q in src:
        rel=q.relative_to(x.folder).with_suffix('.npy');name='_'.join(rel.with_suffix('').parts)
        examine(q,x.raw/rel,name,x.dest)
