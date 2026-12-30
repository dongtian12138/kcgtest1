"""Exact finite-window means of recorded piecewise-constant normal loads.
No replacement of the raw B4 peak or the post-release mechanical decision.
"""
import sys,argparse,numpy as np,hashlib,json,csv
from pathlib import Path
from 峰值 import read,digest
dest=Path(__file__).resolve().parents[1]/'验证/导向/指力'
def windows(edges,y,intervals):
    # The moving integral is piecewise linear. Its only possible interior
    # extrema occur at an input boundary or one shifted by a window length.
    edges=np.asarray(edges,float);y=np.asarray(y,float);dt=np.diff(edges)
    assert len(dt)==len(y)and np.min(dt)>0. and np.isfinite(y).all() and y.min()>=0
    cumulative=np.r_[0.,np.cumsum(dt*y)]
    rows=[]
    for ms in intervals:
        length=ms*.001;best=-1.;at=None
        if edges[-1]-edges[0]<length:raise ValueError('trial shorter than the measurement window')
        left=np.searchsorted(edges,edges[0]+length,side='left')
        right=np.searchsorted(edges,edges[-1]-length,side='right')
        delta=cumulative[left:]-np.interp(edges[left:]-length,edges,cumulative)
        k=int(np.argmax(delta));best=delta[k];at=edges[left+k]-length
        delta=np.interp(edges[:right]+length,edges,cumulative)-cumulative[:right]
        k=int(np.argmax(delta))
        if delta[k]>best:best=delta[k];at=edges[k]
        amp=best/length
        # Reintegrate the winner directly, including both fractional steps.
        i=max(0,np.searchsorted(edges,at)-1);j=min(len(y),np.searchsorted(edges,at+length,side='right'))
        use=np.maximum(0.,np.minimum(at+length,edges[i+1:j+1])-np.maximum(at,edges[i:j]))
        check=use@y[i:j]/length
        assert abs(check-amp)<2.e-6 and 0<=amp<=max(y.max(),0.)+1.e-6
        rows.append(dict(ms=ms,peak_N=float(check),from_s=float(at),to_s=float(at+length)))
    return rows
def test():
    rng=np.random.default_rng(729)
    for i in range(40):
        dt=rng.integers(1,6,120);y=rng.random(len(dt))*50
        if i==0:y[:]=2.
        if i==1:y[:]=0.;y[65]=99.
        edges=np.r_[0.,np.cumsum(dt)/10000];raw=np.repeat(y,dt)
        for q in windows(edges,y,[.5,1.,2.5,5.,10.]):
            length=round(q['ms']*10.)
            assert abs(np.convolve(raw,np.ones(length)/length,'valid').max()-q['peak_N'])<1.e-7
    print('finite windows',40*5,'synthetic checks',flush=True)
def one(p,out):
    m=p.with_name(p.name+'-meter');meta=read(m/'summary.json');assert meta['evidence_sha']==digest(p/'result.json')
    raw=[];dt=[];phases=[];segments=[];sha={}
    for k,key in enumerate(('transfer','entry','finish')):
        if key not in meta['stages']:continue
        log=m/f'{k}.f64';record=meta['stages'][key]
        assert digest(log)==record['file_sha256']
        x=np.memmap(log,'<f8','r').reshape(-1,22);assert len(x)==record['steps']
        assert np.all(abs(x[:,1]-1./record['Hz'])<1.e-12)
        t=x[:,1].copy();raw.append(x[:,4::6].copy());dt.append(t);phases.append(key)
        segments.append(len(x));sha[key]=record['file_sha256']
    f=np.vstack(raw);scale=np.concatenate(dt);timer=np.r_[0.,np.cumsum(scale)]
    assert len(f)==meta['measured_steps'] and np.array_equal(f.max(0),meta['maxima_N'])
    assert abs(timer[-1]-meta['stages'][phases[-1]]['to_end_s'])<2.e-6
    if meta['simulation_time_s'] is not None:assert abs(timer[-1]-meta['simulation_time_s'])<2.e-6
    data=[]
    for j in range(3):
        u=f[:,j];i=int(np.argmax(u));stage=phases[int(np.searchsorted(np.cumsum(segments),i,side='right'))]
        if u[i]>0.:
            lower=i;upper=i
            while lower and u[lower-1]>=u[i]*.5:lower-=1
            while upper+1<len(u)and u[upper+1]>=u[i]*.5:upper+=1
            half_ms=(timer[upper+1]-timer[lower])*1000
        else:half_ms=0.
        data.append(dict(finger=j+1,phase=stage,at_s=float(timer[i+1]),peak=float(u[i]),same_step_N=f[i].tolist(),
                    half_peak_continuous_ms=half_ms,integral_Ns=float(scale@u),
                    windows=windows(timer,u,[1.,5.,10.])))
    out.mkdir(exist_ok=True,parents=True)
    r=dict(trial=p.name,score=meta['outcome'],raw=sha,result=meta['evidence_sha'],steps=len(f),fingers=data)
    (out/(p.name+'.json')).write_text(json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    return r
def batch(root,out,existing=False):
    cases=[x['case']for x in read(out.parent/'八例/C/原始输入核查.json')]
    names=[m+'_'+k for m in ('C','TE')for k in cases]+[a+'_2042_local'for a in 'AB']
    detail=[];blocks=[]
    for n in names:
        path=out/(n+'.json')
        if existing and path.is_file():
            a=read(path)
            match=read(out.parent/'逐步'/(n+'.json'))
            assert a['trial']==n and a['result']==match['receipt']and a['score']==match['outcome']
            assert a['raw']=={k:v['file_sha256']for k,v in match['phases'].items()}
        else:a=one(root/n,out)
        row=dict(trial=n,outcome=a['score'])
        for r in a['fingers']:
            m=r['finger']
            flat=dict(trial=n,finger=m,phase=r['phase'],nominal_peak_N=r['peak'],end_s=r['at_s'],
               half_peak_ms=r['half_peak_continuous_ms'],impulse_Ns=r['integral_Ns'])
            row[f'F{m}_N']=r['peak']
            for w in r['windows']:
                flat[f'peak_mean_{int(w["ms"])}ms_N']=w['peak_N']
                if w['ms']==5.:row[f'F{m}_5ms_N']=w['peak_N']
            detail.append(flat)
        blocks.append(row);print(n,flush=True)
    for label,items in [('逐指时间窗',detail),('各工况',blocks)]:
        with (out/(label+'.csv')).open('w',encoding='utf-8-sig')as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n');w.writeheader();w.writerows(items)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=Path);p.add_argument('--trial',type=Path)
    p.add_argument('--use-checked',action='store_true',help='accept already computed window files only if raw-phase digests match')
    p.add_argument('--out',type=Path,default=dest);u=p.parse_args()
    test()
    if u.batch:batch(u.batch,u.out,u.use_checked)
    if u.trial:one(u.trial,u.out)
