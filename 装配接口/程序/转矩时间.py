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
def velocity(raw,meta,first,end,free,sign,tag,expanded=False):
    rate=meta['rate_rad_s'];hz=meta['hz']
    out=[]
    for limit in [.025,.05,.10,.20]:
        for ms in ([5.,10.,15.,20.,40.]if expanded else [5.,10.,20.,40.]):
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
                net_motion_deg=positions[i+w-1]-(positions[i-w-1]if i>w else 0.)))
        # Also retain broad peaks in the actual resistance. A release impulse
        # is not necessarily a high quasi-static resisting torque or vice versa.
        w=max(1,int(np.rint(ms*hz/1000.)))
        t=np.r_[0.,np.cumsum(u)];y=(t[w:]-t[:-w])/w
        pk,p=find_peaks(y,distance=2*w,prominence=0.)
        if not len(pk):continue
        width=peak_widths(y,pk,rel_height=.5)[0]*1000./hz
        for place,k in enumerate(np.argsort(-p['prominences'],kind='stable')[:12]):
            center=pk[k]+.5*w
            i=int(center)
            left=positions[i-1]if i else 0.
            right=positions[i]if i<len(positions)else left
            point=left+(center-i)*(right-left)
            tips.append(dict(source=tag,direction=s,nominal_ms=ms,points=w,rank=place+1,peak_s=a[first-1,0]+center/hz,
                             angle_deg=point,resistance_Nm=y[pk[k]],prominence_Nm=p['prominences'][k],width_ms=width[k]))
    return rows,tips
def examine(report,payload,label,dest,models=None):
    m=read(report);hz=m['hz'];raw=np.load(payload,mmap_mode='r',allow_pickle=False)
    if not (raw.shape==(m['steps'],40)and checksum(raw)==m['record_sha']):raise ValueError('raw identity')
    assert m['cycle_ok'] and abs(raw[-1,0]-len(raw)/hz)<1.e-7
    T,t,u=plan(m['rate_rad_s'],1000*m['stiffness_Nm_rad'],1000*m['damping_Nms_rad'],m['travel_rad'],m['force_N'])
    assert checksum(u)==m['input_sha256']and T+.77==m['reverse_start_s']
    off=round(m['last_possible_thread_s']*hz)
    assert abs(raw[off,0]-m['mesh_free_by_s'])<1.e-7
    audit={};last_bound=off
    if models is None:
        assert np.all(raw[off:,6]==0.)
    else:
        from 检具分离 import limits,envelopes,clock,Model
        src=models/m['model']/'模型';asset=src/'finish/socket.bin'
        assert sha(asset)==m['mesh_sha'] and sha(src/'model_provenance.json')==m['source_sha']
        geom=Model.from_build(read(src/'model_provenance.json'));S=geom.S
        h=limits(asset);gap,body,ring=envelopes(raw,h,S['ring_out'],S['ring_front'])
        audit=clock(raw,hz,round((T+.77)*hz),gap)
        from 脱牙界限 import certificate,profiles,withdrawal
        proof=certificate(raw,profiles(asset),off,round((T+.77)*hz),audit['first_disjoint_step_zero'])
        back=round((T+.77)*hz)
        audit['projected']=proof
        audit['withdrawal']=withdrawal(raw,geom,back)
        audit['prior_nominal_deg']=m['contact_to_clear_deg']
        audit['nominal_deg']=np.degrees(raw[back-1,3]-raw[off,3])
        audit['projected_script']=sha(Path(__file__).with_name('脱牙界限.py'))
        last_bound=proof['disjoint_through_end_step_zero']+1
        audit.update(geometry=h,nominal_clock_s=raw[off,0],
          from_nominal_crossing_loaded_steps=int(np.count_nonzero(raw[off:,6]>0.)),from_nominal_crossing_N=float(raw[off:,6].max()),
          end_body_upper_mm=body[-1],end_nut_upper_mm=ring[-1],released_midplane=m['end_clear'],
          program=sha(Path(__file__).with_name('检具分离.py')))
        # Keep the original labels as well as an independent classification.
        sign=-1;begin=round((T+.77)*hz)
        counted=bouts(np.c_[raw[:,4],raw[:,3],raw[:,5]*1000],.05,10.,hz,m['rate_rad_s'],sign,begin,len(raw),last_bound)
        audit['separation_recount']=sum(e['kind']=='行程中' for e in counted)
        audit['last_known_mesh_events']=counted
        audit['event_labels_same']=[e['kind']for e in counted]==[e['kind']for e in m['loosen']['events']]
    shoulder=np.where(raw[:,7]>0.)[0][0];assert raw[shoulder,0]==m['first_shoulder_s']
    signed=np.c_[raw[:,4],raw[:,3],raw[:,5]*1000,raw[:,7]]
    dips=[];rapid=[];broad=[]
    for s,begin,end,stop in [(1,round(.19*hz),round((T+.19)*hz),round((T+.19)*hz)),(-1,round((T+.77)*hz),len(raw),off)]:
        dips.extend(velocity(signed,m,begin,end,stop,s,label,models is not None))
        a,b=events(raw,hz,label,s,begin,shoulder if s>0 else last_bound)
        rapid.extend(a);broad.extend(b)
    dest.mkdir(exist_ok=True,parents=True)
    for key,data in [('原判敏感性',dips),('阻力下降',rapid),('阻力突出度',broad)]:save(dest/(label+'_'+key+'.csv'),data)
    summary=dict(source=label,record_sha=m['record_sha'],report=sha(report),fixture=m['input_sha256'],frequency=hz,
        variant=m['model'],counterfactual=m.get('counterfactual'),tighten=m['tighten']['in_travel'],loosen=m['loosen']['in_travel'],
        shoulder_start_s=m['first_shoulder_s'],mesh_clear_s=m['mesh_free_by_s'],travel_deg=m['contact_to_clear_deg'],
        limit_sweep=len(dips),reversal_checks=int(np.sum(raw[:,4]>0)),metric='two adjacent means, no amplitude cutoff')
    if models is not None:
        summary['positive_speed_steps']=summary.pop('reversal_checks')
        summary.update(bound=audit,code=sha(Path(__file__)),torque='compliant handle torque, not thread torque',
          tables={q:sha(dest/(label+'_'+q+'.csv'))for q in ('原判敏感性','阻力下降','阻力突出度')})
    (dest/(label+'.json')).write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(label,summary['tighten'],summary['loosen'],[(round(x['angle_deg'],2),round(x['drop_Nm'],4)) for x in rapid if x['ms']==10. and x['direction']==-1 and x['rank']<=6],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('raw',type=Path)
    p.add_argument('--dest',type=Path,default=home/'验证/平衡/阻力复核')
    p.add_argument('--models',type=Path,help='registered build tree for noncoaxial separation bounds')
    x=p.parse_args();src=list(sorted(x.folder.rglob('*_free_*.json')));assert src
    for q in src:
        rel=q.relative_to(x.folder).with_suffix('.npy');name='_'.join(rel.with_suffix('').parts)
        examine(q,x.raw/rel,name,x.dest,x.models)
