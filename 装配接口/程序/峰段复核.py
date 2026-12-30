"""Fixed-state time refinement of one completed B4 action.
NEVER resumed to create a scored trial. All comparisons run in isolated
working directories. Contact, sensing, noise and control policy are identical.
"""
from pathlib import Path
import os,sys,json,hashlib,tempfile,argparse,subprocess as sp,ctypes as c,time
import numpy as np,mujoco as mj
from 峰值 import read,digest
base=Path(__file__).resolve().parents[1]
def compile_probe(build,path,source_hz):
    # A dedicated comparison reader. It checks the frequency stored by
    # the original program and converts just the integer simulation clock.
    src=build/'finish'
    h=(src/'station.hpp').read_text();text=(src/'continuous.cpp').read_text()
    assert h.count('expect(p.sys.hz);')==1
    h=h.replace('expect(p.sys.hz);',f'expect(loading?{source_hz}:p.sys.hz);')
    a='if(at)Station(source,true).visit(at,p,memory,a,sensor,wrist,out);'
    assert text.count(a)==1
    text=text.replace(a,a+f'''
    if(!at || p.sys.hz%{source_hz})throw std::runtime_error("clock not commensurate");
    step*=p.sys.hz/{source_hz};
''')
    (path/'station.hpp').write_text(h)
    (path/'continuous.cpp').write_text(text)
    sdk=Path(mj.__file__).resolve().parent
    so=path/'observe.so'
    sp.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-O3','-ffp-contract=off',
            '-I'+str(sdk/'include'),*['-I'+str(build/q)for q in ['finish','physics','control']],
            str(path/'continuous.cpp'),str(sdk/'libmujoco.so.3.3.7'),'-Wl,-rpath,'+str(sdk),'-o',str(so)],check=True)
    return so
def load_function(lib,is_L=False):
    f=c.CDLL(str(lib)).screw
    P,I,S=c.c_void_p,c.c_int,c.c_char_p
    f.argtypes=[P]*5+[S,P,I,P,I,P,I,S,S,I,I,I,S,S];f.restype=I
    if is_L:f.argtypes=[P]*5+[S,P,I,P,I,P,I,S,S,I,I,I,S,I,P,S]
    return f
def run(build,trial,path,j,rate,so):
    sys.path[:0]=[str(build/'finish'),str(build)]
    import drive
    source=trial/'start';tail=trial/'finish'
    req=read(tail/'request.json');at=tail/f'trajectory.csv.at_{j}' if j else source/'carry.npz'
    assert digest(source/'carry.npz')==req['initial'] and digest(build/'finish/socket.bin')==req['model']
    assert rate%req['sub']==0 and at.exists()
    env=os.environ;env['J35_LOG']=str(path);env.pop('B4_M2_TRACE',None)
    if env.get('J35_WINDOW_THREAD')=='1':env['B4_M2_TRACE']=str(path/'thread.f64')
    warnings=[]
    def report(msg):warnings.append(str(msg))
    mj.set_mju_user_warning(report)
    with np.load(source/'carry.npz')as a:
        m,d=drive.read(source,'live',a);k,e=drive.read(source,'arm',a)
        wire=a['wire'].copy();line=str(a['line']).encode()
    last=int(env.get('J35_REPLAY_END',j))
    if last<j or last>=len(req['actions']):raise ValueError('action range')
    extra=()
    if m.nq==30:
        assert req['policy']=='L' and (trial/'harness.json').is_file()
        # L needs its full original action table for future release limits.
        last=len(req['actions'])-1
        from physics.build_surface import prepare
        rec=read(trial/'harness.json')
        env.update(F_CORES=str(rec['core_count']),F_LAYOUT=rec['name'],F_POLICY='L',
            F_HAND_MESH=str(prepare(build)),F_HAND_LOG=str(path/'cable_hand.f64'),
            F_HAND_MU=str(read(trial/'wire_contact.json')['mu']),F_ROD=str(path/'loom.f64'),F_LOAD=str(path/'digits.f32'))
        if req['bridge_stress']:env['J_BRIDGE_STRESS']='1'
        else:env.pop('J_BRIDGE_STRESS',None)
        steering=np.ascontiguousarray(req['corridor']['parameters'],dtype=np.float64)
        extra=(13,steering.ctypes.data)
    elif m.nq!=24:raise ValueError('unrecognized controller')
    m.opt.timestep=k.opt.timestep=1./(1920*rate)
    y=np.zeros((last+1,24))
    for i,row in enumerate(req['actions'][:last+1]):y[i,:len(row)]=row
    result=np.zeros_like(y)
    msg=c.create_string_buffer(512);noise=drive.residual();screw=load_function(so,m.nq==30)
    rc=screw(m._address,d._address,k._address,e._address,wire.ctypes.data,line,
        noise.ctypes.data,len(noise),y.ctypes.data,len(y),result.ctypes.data,req['stride'],
        os.fsencode(path/'trace.csv'),os.fsencode(build/'finish/socket.bin'),req['fast'],req['insert'],j,os.fsencode(at),*extra,msg)
    # The isolated comparison ends here, even when a controller would request
    # another action. Retain its rotation-exhausted diagnostic. No pass flag.
    if rc and msg.value!=b'rotation exhausted':raise ValueError(msg.value)
    (path/'run.json').write_text(json.dumps(dict(phase=result[-1].tolist(),warnings=warnings,code=rc,decision=msg.value.decode()if rc else "recorded")))
def metrics(q,hz,exact=True):
    val=q[:,4:].reshape(-1,3,6)
    x=val[:,:,0]
    peaks={'normal':x.max(0).tolist(),'resultant':val[:,:,3].max(0).tolist(),
           'time_s':q[x.argmax(0),0].tolist(),'single_contact':val[:,:,2].max(0).tolist(),
           'impulse_Ns':(x.sum(0)/hz).tolist(),'total_normal':float(x.sum(1).max())}
    # Function of time, not the robot's sensor filter. No raw peaks replaced.
    y=np.vstack([np.zeros(3),np.cumsum(x,axis=0)])
    for ms in [1,2,5,10]:
        n=max(1,int(round(ms*hz/1000)))
        peaks[f'mean_{ms}ms_N']=((y[n:]-y[:-n])/n).max(0).tolist()
    if exact:
        from 力峰时间 import windows
        grid=np.arange(len(x)+1,dtype=float)/hz
        mslist=[1,2,5,10];values=[windows(grid,col,mslist)for col in x.T]
        for idx,ms in enumerate(mslist):
            key=f'mean_{ms}ms_N'
            peaks[f'nearest_{ms}ms_N']=peaks[key]
            peaks[key]=[z[idx]['peak_N']for z in values]
        peaks['mean_windows']='Exact piecewise constant force integral. Nearest-tick values retained separately.'
    return peaks
def compare(build,trial,tmp,j,levels):
    f=trial/'finish';req=read(f/'request.json')
    tag=read(build/'model_provenance.json')['target']
    ledger=trial.with_name(trial.name+'-meter')
    a=read(ledger/'summary.json')
    assert digest(ledger/'2.f64')==a['stages']['finish']['file_sha256']
    original=np.memmap(ledger/'2.f64',mode='r',dtype='<f8').reshape(-1,22)
    z=np.genfromtxt(f/'phases.csv',delimiter=',',names=True)[j]
    start=z['t0'];stop=start+z['duration'];hz=1920*req['sub']
    q=original[(original[:,0]>start+.3/hz)&(original[:,0]<=stop+.3/hz)]
    assert abs(len(q)/hz-z['duration'])<1.e-7 and len(q)>0
    record=dict(trial=trial.name,model=tag,action=j,initial_file_sha256=digest(f/f'trajectory.csv.at_{j}'),pose_time_s=[start,stop],
                original=metrics(q,hz),tests=[])
    assert levels[0]==req['sub']
    save=base/'验证/步长';save.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp)as temp:
        work=Path(temp);lib=compile_probe(build,work,hz)
        for k in levels:
            p=work/str(k);p.mkdir()
            sp.run([sys.executable,'-Bu',str(Path(__file__).resolve()),'--internal',str(build),str(trial),str(p),str(j),str(k),str(lib)],cwd=build,check=True)
            y=np.fromfile(p/'2.f64',dtype='<f8').reshape(-1,22)
            raw=read(p/'run.json')
            common=y[y[:,0]<=stop+.3/(k*1920)]
            item=dict(hz=k*1920,n=len(y),peak=metrics(y,k*1920),common_duration=metrics(common,k*1920),
                decision=raw['decision'],return_code=raw['code'],warnings=raw['warnings'],
                duration_s=len(y)/(k*1920),end_depth_mm=raw['phase'][3],end_play_mm=raw['phase'][4],end_deg=raw['phase'][5])
            if k==levels[0]:
                item.update(exact_original=bool(np.array_equal(q,y)),common_n=min(len(q),len(y)),
                   max_all_fields_error=float(abs(q[:len(y)]-y[:len(q)]).max()))
            # Keep the actual reference event and a ±10 ms window in each resolution.
            t=record['original']['time_s'][int(np.argmax(record['original']['normal']))]
            sub=y[np.abs(y[:,0]-t)<=.01]
            if len(sub):np.savetxt(save/f'{trial.name}_{j}_{k*1920}.csv',sub[:,[0,4,10,16,7,13,19]],
                delimiter=',',fmt='%.12g',comments='',header='t,N1,N2,N3,resultant1,resultant2,resultant3')
            record['tests'].append(item)
            print(tag,j,k,item.get('exact_original'),item.get('max_all_fields_error'),len(y),np.round(item['peak']['normal'],6),np.round(item['peak']['mean_5ms_N'],4),len(item['warnings']),flush=True)
            (save/f'{trial.name}_{j}.json').write_text(json.dumps(record,indent=2))
            if k==levels[0]and not item['exact_original']:raise RuntimeError('failed to reproduce the original trajectory')
if __name__=='__main__':
    if sys.argv[1]=='--internal':
        run(Path(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),Path(sys.argv[7]))
    else:
        parser=argparse.ArgumentParser()
        parser.add_argument('build',type=Path);parser.add_argument('trial',type=Path);parser.add_argument('action',type=int)
        parser.add_argument('--tmp',type=Path);parser.add_argument('--sub',nargs='+',type=int,default=[4,8,16])
        o=parser.parse_args()
        compare(o.build.resolve(),o.trial.resolve(),o.tmp.resolve()if o.tmp else None,o.action,o.sub)
