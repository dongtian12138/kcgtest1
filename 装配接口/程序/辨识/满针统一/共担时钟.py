"""Causal replay of the forward-drive contact packets only.
Match the control order: the previous finger estimate with this packet's
wrist input. Report disagreement; never generate a gate or award a score.
"""
from 进度 import *
from 接触扇区 import get

def moving(z,n):
    out=np.cumsum(np.r_[0.,z])
    return np.r_[np.zeros(n-1),(out[n:]-out[:-n])/n]

def assess(v,path,j):
    base=D/v/path;folder=base/'记录'
    report=O/v/(path+'.json');payload=read(report)
    assert not payload.get('score',payload.get('scored',True))
    table=lines(folder/'trace.csv.qualification')
    candidate=next((k for k in table if int(k['turn'])==j),None)
    if candidate is None:return
    n=int(candidate['approach_n'])
    if n==0:return
    z=next(r for r in lines(folder/'trace.csv.lock')if r['index']==str(j))
    sw=float(z['sigma_Nm']);ref=float(z['open_Nm'])
    s=get(v,folder/'trace.csv.sensing',14);s=s[s[:,1]==j]
    g=get(v,folder/'trace.csv.guard',78);g=g[g[:,1]==j]
    assert np.array_equal(g[:,:2],s[:,:2]) and (np.diff(g[:,0])==32).all()
    assert len(g)>n>24
    x=s[:,3]-ref
    raw_m=x.copy();raw_m[1:]+=10.8*np.diff(x)
    # Packet zero has no previous sample and is outside the test window.
    assert len(g)-n>6
    now=moving(raw_m,6);slow=moving(x,24)
    pre=next(r for r in lines(folder/'trace.csv.preload') if int(r['turn'])==j)
    assert abs(slow[-1]-float(pre['loaded_Nm']))<1e-8,(v,j,slow[-1],pre['loaded_Nm'])
    normal=np.vstack([np.zeros(3),g[:-1,43:46]])
    side=np.vstack([np.zeros(3),g[:-1,46:49]])
    service=float(candidate['reference_Nm'])
    traction=side-.45*normal;cutoff=3.*sw/.0236
    shared=traction.min(1)>cutoff
    threshold=np.maximum(service,.45*.0236*normal.sum(1))
    # Reconstruct the peak channel, including its two simultaneous
    # encoder time stamps, independently of any favourable force.
    ms=moving(x,12);mr=moving(raw_m,12)
    filt=ms.copy();a0=len(s)-n
    disp=np.minimum(s[:-23,5]-s[23:,5],s[:-23,10]-s[23:,10])
    moving23=np.r_[np.zeros(23,dtype=bool),disp>=.20-1.e-8]
    moving23[:a0+23]=False
    filt[moving23]=mr[moving23];filt[:a0+11]=0.
    acc=np.maximum.accumulate(filt)
    assert abs(acc[-1]-float(candidate['approach_peak_Nm']))<1.e-7
    witnessed=False;span=0.;positive=present=low=0;last=None
    lows=[];begin=None;first=None;stopped=False
    for i in range(a0,len(s)):
        if g[i-1,70] or g[i,9]:break
        present=present+1 if shared[i] else 0
        positive=positive+1 if shared[i] and slow[i]>service else 0
        if positive==1:tip=s[i,5]
        if positive>=24:
            span=max(span,tip-s[i,5])
            if not stopped:
                witnessed=True;last=s[i,5]
                if first is None:first=float(g[i,3])
        attained=acc[i]>float(candidate['required_Nm'])
        low=low+1 if witnessed and slow[i]<threshold[i] else 0
        if low==1:
            begin=i
        if begin is not None and (low==0 or i==len(s)-1):
            end=i if not low else i+1
            if end-begin>=6:
                at=min(begin+23,end-1)
                row=dict(length=end-begin,at=at,step=int(g[at,0]),first_s=g[begin,3],when_s=g[at,3],
                    slow_Nm=slow[at],fast_Nm=now[at],target_Nm=threshold[at],share_band_N=cutoff,
                    fast_values_Nm=raw_m[at-5:at+1].tolist(),share_F123_N=traction[at-5:at+1,::-1].tolist(),
                    peak_already=bool(acc[at]>float(candidate['required_Nm'])),
                    overlap=bool(end-begin>=24 and now[at]>threshold[at] and shared[at-5:at+1].all()))
                if end-begin>=24:
                    six=np.flatnonzero((moving(shared.astype(float),6)>=1.-1.e-10)&(np.arange(len(s))>=at))
                    joined=shared&(slow>service)
                    full=np.flatnonzero((moving(joined.astype(float),24)>=1.-1.e-10)&(np.arange(len(s))>=at+23))
                    renewed=int(full[0])if len(full)else None
                    # Command values were logged before processing this tick.
                    # The response to packet i is visible at i+1.
                    still=int(six[0]) if len(six) else len(s)-1
                    stationary=s[at:min(len(s),still+1),10]
                    row.update(recent_above=bool(now[at]>threshold[at]),
                         first_six_s=float(g[still,3]) if len(six)else None,
                         verified_s=float(g[renewed,3]) if renewed is not None else None,
                         delay_ms=(renewed-at)*1000/240 if renewed is not None else None,
                         before_six_command_span_deg=float(np.ptp(stationary)),
                         actual_window_ms=(still-at)*1000/240. if len(six)else None)
                lows.append(row)
            begin=None
        if not attained and (low>=24 or witnessed and span>=2.18-1.e-10 and last-s[i,5]>=2.18):
            stopped=True
    return dict(j=j,source=path,approach_n=n,report=sha(report),first_shared_s=first,
        peak=acc[-1],periods=lows,code=sha(Path(__file__)),record_only=True)

def run():
    rows=[]
    for v,d,j in [
      ('P55','同抓/seal_mode+phase_grid/flank_entry/C_L05_208_213',208),
      ('P55','同抓/seal_mode+phase_grid/flank_normal/C_L05_208_213',208),
      ('P55','同抓/seal_mode+phase_grid/coherent_return/C_L05_208_213',208),
      ('P55','同抓/seal_mode+phase_grid/coherent_rate/C_L05_208_213',208),
      ('P55','试段/confirmed_seal/C_L05_178_213',208),
      ('P55','同抓/seal_mode/phase_grid/C_L05_179_213',193),
      ('P55','同抓/seal_mode/phase_grid/C_L05_179_213',208),
      ('P56','试段/seal_mode/C_L01_178_198',193),
      ('P57','同抓/indexed_seal+phase_grid/phase_grid/C_L13_254_273',268),
      ('P58','同抓/indexed_seal+traction_view/phase_grid/C_L03_193_198',193),
      ('P59','同抓/seal_mode+full_sector+phase_grid/flank_normal/C_L17_223_228',223),
      ('P59','同抓/seal_mode+full_sector+phase_grid/coherent_return/C_L17_223_228',223),
      ('P60','试段/phase_grid/C_L09_178_228',208),
      ('P60','同抓/phase_grid/confirmed_seal/C_L09_208_228',208),
      ('P60','同抓/phase_grid/settled_share/C_L09_208_213',208)]:
        if not (O/v/(d+'.json')).exists():continue
        r=assess(v,d,j)
        if r is None:continue
        rows.append(r)
        print(v,j,d.split('/')[-2],r['first_shared_s'],[(e['length'],round(e['when_s'],3),round(e['slow_Nm'],3),round(e['fast_Nm'],3),e['overlap'])for e in r['periods']])
    # Audit the historical onset from the original delivered data.
    failures=next(x for x in rows if 'flank_normal/C_L05' in x['source'])
    assert any(p['step']==2459008 and p['overlap'] for p in failures['periods'])
    write(O/'视觉落指/共担时钟.json',dict(sample_rate=240,simulation_rate=7680,unscored=True,records=rows))
if __name__=='__main__':assert __debug__;run()
