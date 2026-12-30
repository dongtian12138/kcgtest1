"""Compare the original and support-cone contact selectors from exactly the same
archived state and the same applied commands. No state from the comparison enters a trial.
"""
import os,sys,tempfile,argparse,subprocess as sp,numpy as np,json
from pathlib import Path
from 短窗复核 import compile_window,metrics,read,digest,base
from 局部牙侧 import install
def study(build,trial,temp,highest,center='teeth'):
    meta=read(build/'model_provenance.json')
    assert meta['source_nq']==24
    f=trial/'finish';meter=trial.with_name(trial.name+'-meter')
    req=read(f/'request.json');orig=read(meter/'summary.json')
    assert digest(meter/'2.f64')==orig['stages']['finish']['file_sha256']
    nsub=req['sub'];hz=1920*nsub
    x=np.memmap(meter/'2.f64',mode='r',dtype='<f8').reshape(-1,22)
    f64=np.memmap(meter/'m2_steps.f64',mode='r',dtype='<f8').reshape(-1,18)
    assert len(x)==len(f64)
    i0=int(np.argmax(f64[:,9])) if center=='teeth' else int(np.argmax(x[:,[4,10,16]].max(1)))
    t=float(x[i0,0])
    phases=np.genfromtxt(f/'phases.csv',delimiter=',',names=True)
    act,=np.flatnonzero((phases['t0']<t)&(phases['t0']+phases['duration']>=t-1.e-8))
    last=int(act);j=last
    while j>0 and not (f/f'trajectory.csv.at_{j}').is_file():j-=1
    if j<1:raise ValueError('no preceding full checkpoint')
    start=phases[j]['t0'];stop=phases[last]['t0']+phases[last]['duration']
    sel=(x[:,0]>start+.3/hz)&(x[:,0]<=stop+.3/hz)
    q=x[sel];w=f64[sel];i=np.argmin(abs(q[:,0]-t))
    first=max(0,i-round(.025*hz));end=min(len(q),i+1+round(.025*hz));ref=q[first:end]
    print('target',trial.name,'actions',j,last,'at',t,'samples',len(q),len(ref),flush=True)
    info=dict(source=trial.name,sleeve=meta['target'],start=j,last=last,peak_s=t,window_samples=len(ref),trigger=center,
        checkpoint_sha=digest(f/f'trajectory.csv.at_{j}'),pose_force_sha=digest(meter/'2.f64'),before_contact_sha=digest(meter/'m2_steps.f64'),
        frequency=hz,comparisons=[])
    root=base/'验证/牙侧对照';root.mkdir(exist_ok=True)
    curve=[]
    with tempfile.TemporaryDirectory(dir=temp)as d:
        d=Path(d);libs={}
        for key in ('original','support'):
            p=d/key;p.mkdir()
            if key=='support':
                install(build/'finish',p)
                for header in (build/'finish').glob('*.hpp'):
                    if not (p/header.name).exists():(p/header.name).write_bytes(header.read_bytes())
                info['comparison_headers']={n:digest(p/n)for n in ('surface.hpp','crossing.hpp')}
            libs[key]=compile_window(build,p,source_hz=hz)
        for level in [0]+[1<<k for k in range(int(highest).bit_length())]:
            for mode in (['original'] if not level else ['original','support']):
                p=d/f'{mode}_{level}';p.mkdir()
                env={**os.environ,'SAMPLE_STEPS':str(len(q)),'J35_REPLAY_END':str(last),'SAMPLE_DIR':str(d),
                    'SAMPLE_FIRST':str(first),'SAMPLE_END':str(end),'SAMPLE_SCALE':str(level),'J35_WINDOW_THREAD':'1'}
                sp.run([sys.executable,'-Bu',str(Path(__file__).with_name('峰段复核.py')),'--internal',str(build),str(trial),str(p),str(j),str(nsub),str(libs[mode])],env=env,cwd=build,check=True)
                raw=read(p/'run.json')
                tick=np.fromfile(p/'2.f64','<f8').reshape(-1,22)
                b=np.fromfile(p/'thread.f64','<f8').reshape(-1,18)
                if not level:
                    assert np.array_equal(q,tick)and np.array_equal(w,b)
                    info.update(original_action_exact=True,commands_sha=digest(d/'actions'));continue
                if level==1 and mode=='original':
                    assert np.array_equal(ref,tick)and np.array_equal(w[first:end],b)
                    info['original_window_exact']=True
                assert len(tick)==len(b)==len(ref)*level and abs(tick[level-1::level,0]-ref[:,0]).max()<1.e-7
                assert np.all(b[:,0]==b[:,1]) and np.all(b[:,0]==b[:,2])
                assert digest(d/'actions')==info['commands_sha']
                r=metrics(tick,hz*level)
                k0=int(b[:,9].argmax());y=b[:,9];n=round(.005*hz*level);s=np.r_[0.,y.cumsum()]
                row=dict(solver=mode,level=level,hz=hz*level,finger_peaks_N=r['normal'],finger_5ms_N=r['mean_5ms_N'],
                    warnings=raw['warnings'],max_normal_N=float(max(y)),peak_t_s=float(tick[k0,0]),
                    mean_peak_5ms_N=float(max(s[n:]-s[:-n])/n),contact_impulse_Ns=float(sum(y)/(hz*level)),
                    maximum_overlap_um=float(max(0.,-1000.*min(b[:,17]))),all_projected=True,points_at_peak=int(b[k0,4]),
                    supplemental_at_peak=int(b[k0,5]),supplement_count=int(sum(b[:,5])),peak_hand_N=tick[k0,[4,10,16]].tolist(),
                    angle_net_deg=float(np.degrees(tick[-1,3]-tick[0,3])),depth_end_mm=float(b[-1,16]))
                print(mode,level,round(row['max_normal_N'],3),round(row['mean_peak_5ms_N'],3),row['supplement_count'],np.round(row['finger_peaks_N'],2),flush=True)
                info['comparisons'].append(row)
                curve.append(np.c_[ref[:,0],np.full(len(ref),level),np.full(len(ref),int(mode=='support')),y.reshape(len(ref),level).max(1)])
                (root/(trial.name+'_'+center+'.json')).write_text(json.dumps(info,ensure_ascii=False,indent=2))
    np.savetxt(root/(trial.name+'_'+center+'.csv'),np.vstack(curve),delimiter=',',header='t_s,subdivision,local_support,peak_thread_N',comments='',fmt='%.10g')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('build',type=Path);a.add_argument('trial',type=Path)
    a.add_argument('--highest',type=int,choices=[1,2,4,8,16,32,64],default=16);a.add_argument('--tmp',type=Path)
    a.add_argument('--center',choices=['teeth','hand'],default='teeth')
    u=a.parse_args();study(u.build.resolve(),u.trial.resolve(),u.tmp,u.highest,u.center)
