"""A short fixed-input integration test at a spontaneous release, not
a changed controller. Capture from the previous ordinary turn only.
No simulated state variable or reaction is added to the online inputs.
"""
from pathlib import Path
import sys,os,subprocess as sp,math,shutil,inspect
import numpy as np
from 封版 import ad,origin
from 复证峰窗 import library
from 比对实参 import read,write,sha,report
from 指令与驱动 import raw,table
from 同握验算 import digest
def restore_history(m,base,offsets,reversals):
    # Station does not persist the sign used to choose the next rewind.
    # Recover it solely from the past command ledger. Do not substitute
    # logged motor targets for the nominal history check.
    src=inspect.getsource(library)
    marker="    if renewed:"
    assert src.count(marker)==1 and reversals==1
    source=src.replace(marker,"    change+='        reverse_done=true;reversed_sectors=1;\\n'\n"+marker)
    ns=library.__globals__.copy()
    exec(compile(source,'<recover-rewind-state>','exec'),ns)
    return ns['library'](m,base,offsets,False,False)
def execute(m,t,lib,work,sample,key,lo,hi,factor):
    if not (work/'run.json').is_file():
        assert shutil.disk_usage(m).free>307*2**30
        work.mkdir()
        env=dict(os.environ,SAMPLE_FIRST=str(lo),SAMPLE_END=str(hi),SAMPLE_STEPS=str(hi),
            SAMPLE_SCALE=str(factor),SAMPLE_DIR=str(sample),J35_REPLAY_END=str(key),J35_WINDOW_THREAD='1',
            OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        for k in ('PYTHONPATH','KCG_ORIGINAL','PYTHONHOME','J35_COMPARE_MOTOR','J35_BEARING_LOG','F_ORBIT_LEDGER','J35_SINGLE_TEST'):env.pop(k,None)
        sp.run([sys.executable,'-Bu',ad/'程序/短窗复核.py','--internal',m,t,work,str(key),'4',lib],env=env,cwd=m,check=True)
    a=read(work/'run.json');assert not a['warnings']and a['code']==0
    return raw(work/'2.f64',22),raw(work/'thread.f64',18)
def check(U,v,tag,key,measure):
    e=U/v/'新策略/联试整程';m=e/'A/模型';t=e/'整程'/tag;f=t/'finish';meter=t.with_name(tag+'-meter')
    rows=table(f/'trajectory.csv.forces');loc={};idx=0
    for b in rows:
        j=int(b['index'])
        if j<0:continue
        n=int(b['steps']);loc[j]=(idx,idx+n,int(b['act']));idx+=n
    start,_,act=loc[key];l,h,op=loc[measure]
    assert act==6 and op==12 and measure==key+12
    assert not any(q['work']=='1'or q['original']=='1'or q['repeat']=='1'or q['release']=='1' for q in table(f/'trajectory.csv.regrasp')if int(q['turn'])<key)
    past=[x for x in table(f/'trajectory.csv.policy')if int(x['index'])<key and x['record']=='turn']
    reversed_at=[int(x['index']) for x in past if float(x['command_deg'])<0]
    assert len(reversed_at)==1 and int(past[-1]['index'])==key-15 and float(past[-1]['command_deg'])>0
    prior=next(x for x in table(f/'trajectory.csv.qualification') if int(x['turn'])==key-15)
    assert int(prior['reverse_count'])==len(reversed_at)and prior['request_support']=='0'
    z=raw(f/'m2_steps.f64',18);y=raw(meter/'2.f64',22);assert min(len(z),len(y))>=h
    touched=l+int(np.flatnonzero(y[l:h][:,[4,10,16]].max(1)>0)[0])
    loss=l+int(np.flatnonzero(z[l:h,9]==0)[0])
    assert l+385<touched<loss<h-385 and np.min(z[l:touched,9])>0
    offsets=[touched-384-start,touched-32-start]
    lo=min(offsets);hi=loss-start+385;assert start+hi<h
    base=U/'独立诊断'/v/tag/'脱卡';base.mkdir(parents=True,exist_ok=True)
    input_file=t/'input.json';spec=read(input_file)
    assert all(sha(m/k)==v0 for k,v0 in spec['source'].items())
    driver=origin/'复证峰窗.py';src=ad/'程序/短窗复核.py'
    plan=dict(code=sha(Path(__file__)),trial=tag,version=v,driver=sha(driver),window=sha(src),input=sha(input_file),
        station=key,station_sha=sha(f/f'trajectory.csv.at_{key}'),measure=measure,trial_start_step_zero=start,
        touch_step_zero=touched,loss_step_zero=loss,offsets=offsets,end_exclusive=hi,
        n=hi,prior_reverse=reversed_at,compare_steps=[1,2,4,8,16],nominal_hz=7680,reference=dict(finger=digest(y[start:start+hi]),thread=digest(z[start:start+hi])),
        question='Under fixed commands, does the thread contact unload after the height probe? Repeat from two states captured before first hand contact. Full trial unchanged.')
    path=base/'allocation.json'
    if not path.exists():
        lib=restore_history(m,base,offsets,len(reversed_at))
        write(path,dict(plan,lib=sha(lib),instrument=sha(base/'probe.cpp')))
    else:
        lib=base/'probe.so';assert read(path)==dict(plan,lib=sha(lib),instrument=sha(base/'probe.cpp'))
    work=base/'nominal'
    nominal,rigid=execute(m,t,lib,work,base,key,lo,hi,0)
    assert len(nominal)==len(rigid)==hi
    assert digest(nominal)==plan['reference']['finger']and digest(rigid)==plan['reference']['thread']
    same={}
    for name,original,d,w in [('trace.csv.poses','trajectory.csv.poses',1,31),
        ('trace.csv.sensing','trajectory.csv.sensing',32,14),('trace.csv.guard','trajectory.csv.guard',32,78),
        ('trace.csv.mesh','trajectory.csv.mesh',1,4),('pressure.f64','pressure.f64',1,12)]:
        q0=raw((meter if original=='pressure.f64'else f)/original,w)
        q1=raw(work/name,w);assert abs(len(q1)-((start+hi)//d-start//d))<=1
        assert digest(q1)==digest(q0[start//d:start//d+len(q1)]),name
        same[name]=dict(count=len(q1),sha=digest(q1))
    print('exact physical and measured history',hi,len(same)+2,flush=True)
    buf=(base/'actions').read_bytes();size=len(buf)//(hi-lo);assert size*(hi-lo)==len(buf) and size%8==0
    results=[]
    for offset in offsets:
        branch=base/('pre'+str(touched-start-offset));branch.mkdir(exist_ok=True)
        for name,b in [('event',(base/f'snap{offset}').read_bytes()),('actions',buf[(offset-lo)*size:]),('lip',(base/f'lip{offset}').read_bytes())]:
            if not(branch/name).is_file():(branch/name).write_bytes(b)
            assert (branch/name).read_bytes()==b
        for factor in plan['compare_steps']:
            dest=branch/str(factor)
            obs,g=execute(m,t,lib,dest,branch,key,offset,hi,factor)
            assert len(obs)==len(g)==factor*(hi-offset)
            assert np.max(abs(obs[factor-1::factor,0]-y[start+offset:start+hi,0]))<1.e-6
            if factor==1:
                assert digest(g)==digest(z[start+offset:start+hi]) and digest(obs)==digest(y[start+offset:start+hi])
            sz=g[:,9];freed=np.flatnonzero(sz==0)
            sec=1./(7680*factor);zero=touched-start-offset
            record=dict(factor=factor,hz=7680*factor,before=zero,steps=len(g),unloaded=bool(len(freed)),
                 unload_delay_ms=(int(freed[0])+1-zero*factor)*sec*1000 if len(freed) else None,
                 last_depth_mm=float(g[-1,16]),final_thread_N=float(sz[-1]),actual_half_step_s=sec/2,
                 thread_range_N=[float(sz.min()),float(sz.max())],finger_peak_N=obs[:,[19,13,7]].max(0).tolist(),
                 min_gap_um=float(g[:,17].min()*1000),body_change_mm=float(g[-1,16]-g[0,16]),
                 ring_body_change_deg=math.degrees(float(obs[-1,3]-obs[0,3])),
                 biggest_step_um=float(1000*np.abs(np.diff(g[:,16])).max()),commands=sha(branch/'actions'),
                 station=sha(branch/'event'),finger=digest(obs),thread=digest(g))
            results.append(record)
            print(zero,factor,record['unload_delay_ms'],record['last_depth_mm'],record['final_thread_N'],flush=True)
    write(report/v/'独立起步'/(tag+'_脱卡步长.json'),dict(**read(path),verified=same,results=results,scored=False,
        scope='Short fixed-input numerical check only. Both starting snapshots come from the same 7680 Hz history.'))
if __name__=='__main__':
    assert __debug__;check(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
