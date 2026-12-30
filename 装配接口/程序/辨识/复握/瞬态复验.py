"""Control-preserving local integration check. Replay the actual command
history, then subdivide a short physical interval. Never modify the final
trial, access live hardware or replace the recorded force or grade."""
from pathlib import Path
import sys,os,subprocess as sp,inspect,json,shutil,tempfile
import numpy as np
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parents[1]),str(here.parent),str(here.parent/'并行')]
from 整程 import base,read,sha
from 同起点 import table
from 整段复核 import window
from 几何 import once,flags
import 短窗复核 as original
def compile_compatible(m,root):
    text=once(inspect.getsource(original.compile_window),'str(f),str(sdk/','str(f),*flags(src),str(sdk/')
    scope=dict(vars(original),flags=flags)
    exec(compile(text,'<registered-cuda-window>','exec'),scope)
    return scope['compile_window'](m,root)
def test(e,dest,tag):
    src=dest/'瞬时失载'/(tag+'.json')
    u=read(src);assert u['tag']==tag
    m=e/tag.split('_')[0]/'模型';t=e/'整程'/tag;f=t/'finish';meter=t.with_name(tag+'-meter')
    assert u['trajectory']==sha(t/'manifest.json')
    assert all(sha(m/k)==v for k,v in read(t/'input.json')['source'].items())
    assert sha(meter/'2.f64')==u['digest']['2.f64']
    sig=np.memmap(meter/'2.f64','<f8','r').reshape(-1,22)
    phase=table(f/'trajectory.csv.forces')
    controls=table(f/'trajectory.csv.regrasp')
    finalmark=min([int(a['open']) for a in controls if a['original']=='1']or[100000])
    events=[('zero',q['first'])for q in u['events']if q['count']==1]
    peak=int(np.unravel_index(sig[:,[19,13,7]].argmax(),(len(sig),3))[0])
    events.append(('peak',peak))
    assert len(events)<=6
    work=e/'瞬态'/tag;work.mkdir(parents=True,exist_ok=True)
    lib=compile_compatible(m,work)if not(work/'probe.so').exists()else work/'probe.so'
    out=dest/'瞬态';out.mkdir(exist_ok=True,parents=True)
    for typ,idx in events:
        path=out/(tag+'_'+typ+'_'+str(idx)+'.json')
        if path.exists():
            assert read(path)['driver']==sha(Path(__file__));continue
        s=0
        for r in phase:
            n=int(r['steps']);act=int(r['index'])
            if s<=idx<s+n:break
            s+=n
        assert int(r['act'])==6 and act<finalmark and act>0
        key=f/f'trajectory.csv.at_{act}';assert sha(key)==read(t/'manifest.json')['finish/'+key.name]
        length=round(.006*7680);a=idx-length;b=idx+length+1
        assert a>s and b<s+n
        obj=dict(case=tag,event=typ,stage=act,step_zero=idx,original_s=sig[idx,0],source=sha(src),referenced=sha(meter/'2.f64'),
                 binary=sha(lib),instrument=sha(work/'probe.cpp'),driver=sha(Path(__file__)),start_clock=sig[a-1,0],original_rate=7680,
                 start_step=a,stop_step_exclusive=b,capture_step=s,unchanged=True,rows=[])
        folder=work/(typ+'_'+str(idx));folder.mkdir(exist_ok=True)
        for level in (0,1,2,4,8,16,32,64):
            log=folder/str(level)
            env=dict(os.environ,SAMPLE_STEPS=str(b-s),J35_REPLAY_END=str(act),SAMPLE_DIR=str(folder),
                SAMPLE_FIRST=str(a-s),SAMPLE_END=str(b-s),SAMPLE_SCALE=str(level),
                OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
            for k in ('PYTHONPATH','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_WINDOW_THREAD','J35_BEARING_LOG','F_ORBIT_LEDGER','J35_SINGLE_TEST'):env.pop(k,None)
            if not (log/'run.json').exists():
                log.mkdir()
                sp.run([sys.executable,'-Bu',base/'程序/短窗复核.py','--internal',m,t,log,str(act),'4',lib],env=env,cwd=m,check=True)
            code=read(log/'run.json');assert code['code']==0 and not code['warnings']
            y=np.fromfile(log/'2.f64','<f8').reshape(-1,22)
            if level==0:
                assert y.tobytes()==sig[s:b].tobytes(),(typ,idx,'baseline')
                obj.update(shared=b-s,record=sha(log/'2.f64'),commands=sha(folder/'actions'),snapshot=sha(folder/'event'))
                print('matched',tag,typ,act,b-s,flush=True)
                continue
            assert len(y)==(b-a)*level and np.max(abs(y[level-1::level,0]-sig[a:b,0]))<1.e-6
            assert np.max(abs(y[:,1]-1./(7680*level)))<1.e-10
            if level==1:assert y.tobytes()==sig[a:b].tobytes()
            item=y[:,[19,13,7]];count=(y[:,[17,11,5]]>0).sum(1)
            assert not np.any(y[:,[21,15,9]]) and not (log/'cable_hand.f64').stat().st_size
            row=dict(factor=level,rate=7680*level,peak_N=item.max(0).tolist(),average_peak_1ms_N=window(item,level),
                     average_peak_10ms_N=window(item,level*10),impulse_Ns=(item.sum(0)/(7680*level)).tolist(),
                     ring_0_to_3=np.bincount(count,minlength=4).tolist(),unloaded_us=int((count==0).sum())*1.e6/(7680*level),
                     min_sum_N=float(y[:,[17,11,5]].sum(1).min()),sha=sha(log/'2.f64'))
            obj['rows'].append(row)
            print(typ,level,np.round(row['peak_N'],3),round(row['unloaded_us'],4),flush=True)
        path.write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    assert __debug__;test(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3])
