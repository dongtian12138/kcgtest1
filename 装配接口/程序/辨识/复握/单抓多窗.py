"""Recreate a stroke once. Save K windows with complete integration
state and the identical actuator samples. Compare the actual pressure
of each window byte by byte before changing the numerical resolution."""
from pathlib import Path
import os,sys,json,inspect,subprocess as sp
import numpy as np
from 瞬态复验 import here,original,once,flags,read,sha,table,base,window
def compile_windows(m,folder,offsets):
    text=once(inspect.getsource(original.compile_window),'str(f),str(sdk/','str(f),*flags(src),str(sdk/')
    mark='if(index_probe==first0)Station(scratch+"/event",false).visit(at,p,memory,a,sensor,wrist,out);'
    assert all(isinstance(k,int)and k>=0 for k in offsets)
    commands=[mark.replace('==first0','=='+str(k)).replace('"/event"','"/snap'+str(k)+'"')for k in offsets]
    text=once(text,mark,'\n            '.join(commands))
    scope=dict(vars(original),flags=flags)
    exec(compile(text,'<independent-windows>','exec'),scope)
    return scope['compile_window'](m,folder)
def execute(m,t,lib,work,sample,key,lo,hi,factor):
    if not (work/'run.json').is_file():
        work.mkdir()
        opts=dict(os.environ,SAMPLE_FIRST=str(lo),SAMPLE_END=str(hi),SAMPLE_STEPS=str(hi),
            SAMPLE_SCALE=str(factor),SAMPLE_DIR=str(sample),J35_REPLAY_END=str(key),
            OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        for k in ['PYTHONPATH','KCG_ORIGINAL','PYTHONHOME','J35_COMPARE_MOTOR','J35_WINDOW_THREAD','J35_BEARING_LOG','F_ORBIT_LEDGER','J35_SINGLE_TEST']:opts.pop(k,None)
        sp.run([sys.executable,'-Bu',base/'程序/短窗复核.py','--internal',m,t,work,str(key),'4',lib],env=opts,cwd=m,check=True)
    a=read(work/'run.json');assert not a['warnings']and a['code']==0
    return np.fromfile(work/'2.f64','<f8').reshape(-1,22)
def run(e,ev,tag):
    item=ev/'瞬时失载'/(tag+'.json');report=read(item)
    a=e/'整程'/tag;f=a/'finish';m=e/tag.split('_')[0]/'模型';log=a.with_name(tag+'-meter')/'2.f64'
    assert sha(log)==report['digest']['2.f64'] and sha(a/'manifest.json')==report['trajectory']
    assert all(sha(m/k)==v for k,v in read(a/'input.json')['source'].items())
    y=np.memmap(log,'<f8','r').reshape(-1,22)
    i=int(np.argmax(y[:,[19,13,7]].max(1)))
    raw=sorted([('zero',r['first'])for r in report['events']if r['count']==1]+[('peak',i)],key=lambda r:r[1])
    folder=e/'多窗'/tag;out=ev/'瞬态';out.mkdir(exist_ok=True,parents=True)
    width=round(7680*.006);s=0;count=0
    for row in table(f/'trajectory.csv.forces'):
        k=int(row['index']);n=int(row['steps']);targets=[(v,i)for v,i in raw if s<=i<s+n]
        if not targets or k<0:s+=n;continue
        assert row['act']=='6'and 0<len(targets)<=5 and 0<k
        assert all(s<=i-width and i+width<s+n for _,i in targets)
        print('target',tag,k,targets,flush=True)
        root=folder/str(k);root.mkdir(exist_ok=True,parents=True)
        offsets=[int(i-s-width)for v,i in targets]
        first=min(offsets);last=max(offsets)+2*width+1
        stamp=dict(code=sha(Path(__file__)),inputs=sha(item),model=sha(m/'finish/continuous.cpp'),event=sha(f/f'trajectory.csv.at_{k}'),indices=offsets)
        lib=root/'probe.so'
        if (root/'capture.json').exists():
            assert stamp==read(root/'capture.json')
        else:
            lib=compile_windows(m,root,offsets)
            (root/'capture.json').write_text(json.dumps(stamp,indent=1)+'\n')
        common=execute(m,a,lib,root/'nominal',root,k,first,last,0)
        assert common.tobytes()==y[s:s+last].tobytes()
        size=(root/'actions').stat().st_size//(last-first)
        assert size%8==0 and (root/'actions').stat().st_size==size*(last-first)
        correct=sha(root/'nominal/2.f64')
        print('shared',last,'vs separate',sum(u+2*width+1 for u in offsets),flush=True)
        for (typ,idx),off in zip(targets,offsets):
            start=idx-width;stop=idx+width+1
            cap=root/(typ+'_'+str(idx));cap.mkdir(exist_ok=True)
            args=(root/'actions').read_bytes()[(off-first)*size:(off-first+stop-start)*size]
            assert len(args)==(stop-start)*size
            (cap/'event').write_bytes((root/('snap'+str(off))).read_bytes())
            (cap/'actions').write_bytes(args)
            data=dict(case=tag,event=typ,stage=k,step_zero=idx,source=sha(item),referenced=sha(log),binary=sha(lib),instrument=sha(root/'probe.cpp'),
                driver=sha(Path(__file__)),original_rate=7680,original_s=y[idx,0],start_clock=y[start-1,0],start_step=start,stop_step_exclusive=stop,
                capture_step=s,unchanged=True,rows=[],record=correct,shared=last,shared_targets=len(targets),
                commands=sha(cap/'actions'),snapshot=sha(cap/'event'))
            for level in (1,2,4,8,16,32,64):
                p=cap/str(level);val=execute(m,a,lib,p,cap,k,off,off+(stop-start),level)
                assert len(val)==(stop-start)*level and np.max(abs(val[level-1::level,0]-y[start:stop,0]))<1.e-6
                if level==1:assert val.tobytes()==y[start:stop].tobytes()
                assert np.max(abs(val[:,1]-1./(7680*level)))<1.e-10
                x=val[:,[19,13,7]];ring=(val[:,[17,11,5]]>0).sum(1)
                assert not np.any(val[:,[21,15,9]]) and not (p/'cable_hand.f64').stat().st_size
                b=dict(factor=level,rate=7680*level,peak_N=x.max(0).tolist(),average_peak_1ms_N=window(x,level),
                     average_peak_10ms_N=window(x,level*10),impulse_Ns=(x.sum(0)/(7680*level)).tolist(),
                     ring_0_to_3=np.bincount(ring,minlength=4).tolist(),unloaded_us=int((ring==0).sum())*1.e6/(7680*level),
                     min_sum_N=float(val[:,[17,11,5]].sum(1).min()),sha=sha(p/'2.f64'))
                data['rows'].append(b)
            (out/(tag+'_'+typ+'_'+str(idx)+'.json')).write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
            print('complete',idx,[(u['factor'],round(max(u['peak_N']),2),round(u['unloaded_us'],1))for u in data['rows']],flush=True);count+=1
        s+=n
    assert count==len(raw)
if __name__=='__main__':
    assert __debug__;run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3])
