"""Hold actuator commands identical around a peak. Compare integration rates
without feeding back a shifted wrist command or injecting any object pose.
Diagnostic-only. Never write a new pass/fail result to the trial.
"""
from pathlib import Path
import numpy as np,tempfile,subprocess as sp,os,sys,json,csv,argparse
from 峰段复核 import read,digest,metrics,run
import mujoco as mj
base=Path(__file__).resolve().parents[1]
def compile_window(build,path,coupled=False):
    if coupled:
        # Optional numerical counterexample. Never installed in the controller.
        plant=(build/'finish/plant.hpp').read_text()
        servo=(base/'程序/对照/同拍求解.hpp').read_text()
        assert plant.count('mj_step2(m,d);')==1 and plant.count('    void solve(){')==1
        plant=plant.replace('    void solve(){',servo+'\n    void solve(){')
        plant=plant.replace('mj_step2(m,d);','if(std::getenv("J35_COMPARE_MOTOR")==nullptr)mj_step2(m,d);else servo_step2();')
        (path/'plant.hpp').write_text(plant)
    src=build/'finish';s=(src/'continuous.cpp').read_text()
    anchor='    if(at)Station(source,true).visit(at,p,memory,a,sensor,wrist,out);'
    point='            p.step(a.carried);'
    is_L='out,daq,bridge,release,clamp,motion);' in s
    if is_L:
        assert not coupled,'coupled comparison is for the idealized B4 drives only'
        anchor=anchor.replace('wrist,out);','wrist,out,daq,bridge,release,clamp,motion);')
    assert s.count(anchor)==1 and s.count(point)==1
    s=s.replace(anchor,anchor+r"""
    const std::string scratch=std::getenv("SAMPLE_DIR");
    int step_in_replay=0;
    const int first0=std::atoi(std::getenv("SAMPLE_FIRST"));
    const int stop0=std::atoi(std::getenv("SAMPLE_END"));
    const int refinement=std::atoi(std::getenv("SAMPLE_SCALE"));
    const int width=int(p.m->nu)+1;
    if(!at || p.sys.hz!=7680 || first0<0 || stop0<=first0)
        throw std::runtime_error("incorrect sample or clock");
    if(refinement){
        // Original snapshot, including contact shortlist anchors, encoder
        // history and the live cable. The station format checks the old clock.
        Station(scratch+"/event",true).visit(at,p,memory,a,sensor,wrist,out);
        std::ifstream sample(scratch+"/actions",std::ios::binary);
        const double dt0=p.sys.dt;
        std::vector<double> v(width);
        p.sys.hz*=refinement; p.sys.dt=dt0/refinement;
        p.m->opt.timestep=p.sys.dt;
        p.servo.dt=p.sys.dt;
        for(int k=first0;k<stop0;k++){
            sample.read(reinterpret_cast<char*>(v.data()),width*sizeof(double));
            if(!sample)throw std::runtime_error("sample read");
            // Only the motor targets and the carried cable/support state
            // are replayed. The ring and arm still move by their dynamics.
            for(int l=0;l<refinement;l++){
                std::copy(v.begin()+1,v.end(),p.d->ctrl);
                p.step(v[0]);
            }
        }
        return;
    }
    std::ofstream sample(scratch+"/actions",std::ios::binary);
""")
    s=s.replace(point,r"""            const int index_probe=step_in_replay++;
            if(index_probe==first0)Station(scratch+"/event",false).visit(at,p,memory,a,sensor,wrist,out);
            if(index_probe>=first0&&index_probe<stop0){
                double lev=a.carried;
                sample.write(reinterpret_cast<const char*>(&lev),sizeof(double));
                sample.write(reinterpret_cast<const char*>(d->ctrl),p.m->nu*sizeof(double));
                if(!sample)throw std::runtime_error("sample write");
            }
"""+point)
    if is_L:
        s=s.replace(point,point+'\n            if(index_probe+1==std::atoi(std::getenv("SAMPLE_STEPS")))return;')
        s=s.replace('.visit(at,p,memory,a,sensor,wrist,out);','.visit(at,p,memory,a,sensor,wrist,out,daq,bridge,release,clamp,motion);')
    f=path/'probe.cpp';so=path/'probe.so';f.write_text(s)
    sdk=Path(mj.__file__).resolve().parent
    sp.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-O3','-ffp-contract=off',
            '-I'+str(sdk/'include'),*['-I'+str(build/q)for q in ['finish','physics','control']],
            str(f),str(sdk/'libmujoco.so.3.3.7'),'-Wl,-rpath,'+str(sdk),'-o',str(so)],check=True)
    return so
def check(build,trial,action,tmp,span,coupled=False,last=None,highest=64):
    f=trial/'finish';req=read(f/'request.json')
    assert req['sub']==4
    tag=read(build/'model_provenance.json')['target']
    meter=trial.with_name(trial.name+'-meter')
    assert digest(meter/'2.f64')==read(meter/'summary.json')['stages']['finish']['file_sha256']
    original=np.memmap(meter/'2.f64',mode='r',dtype='<f8').reshape(-1,22)
    phases=np.genfromtxt(f/'phases.csv',delimiter=',',names=True)
    last=action if last is None else last
    assert (f/f'trajectory.csv.at_{action}').is_file() and last>=action
    start=phases[action]['t0'];stop=phases[last]['t0']+phases[last]['duration'];hz=7680
    q=original[(original[:,0]>start+.3/hz)&(original[:,0]<=stop+.3/hz)]
    assert abs(len(q)/hz-(stop-start))<1.e-7
    j,k=np.unravel_index(q[:,[4,10,16]].argmax(),(len(q),3))
    first=max(0,j-round(hz*span/1000));end=min(len(q),j+round(hz*span/1000)+1);u=q[first:end]
    home=base/'验证'
    cfg=read(build/'model_provenance.json')
    if 'blade_history'in cfg or 'tangential'in cfg.get('valley',''):home=home/'静摩擦'
    folder=home/('隐式对照' if coupled else '固定指令');folder.mkdir(exist_ok=True,parents=True)
    key=f'{trial.name}_{action}_{span}ms'if last==action else f'{trial.name}_{action}-{last}_{span}ms'
    r=dict(trial=trial.name,model=tag,action=action,last_action=last,peak_reference_s=float(q[j,0]),finger=int(k+1),
      interval=[float(u[0,0]-1./hz),float(u[-1,0])],dt_ref_s=1./hz,held_commands=int(end-first),observations=[])
    curves=[]
    with tempfile.TemporaryDirectory(dir=tmp)as temp:
        work=Path(temp);lib=compile_window(build,work,coupled)
        for level in ([0,1,2,4,8,16] if coupled else [0]+[1<<k for k in range(int(highest).bit_length())]):
            p=work/str(level);p.mkdir()
            env=dict(os.environ,SAMPLE_STEPS=str(len(q)),J35_REPLAY_END=str(last),SAMPLE_DIR=str(work),SAMPLE_FIRST=str(first),SAMPLE_END=str(end),SAMPLE_SCALE=str(level))
            env.pop('J35_COMPARE_MOTOR',None)
            if level and coupled:env['J35_COMPARE_MOTOR']='1'
            sp.run([sys.executable,'-Bu',str(Path(__file__).resolve()),'--internal',str(build),str(trial),str(p),str(action),'4',str(lib)],env=env,cwd=build,check=True)
            y=np.fromfile(p/'2.f64',dtype='<f8').reshape(-1,22)
            raw=read(p/'run.json')
            if level==0:
                assert np.array_equal(y,q),'same action did not reproduce'
                r.update(original_action_exact=True,command_sha256=digest(work/'actions'))
                continue
            assert len(y)==level*len(u)
            if level==1 and not coupled:
                r.update(original_window_exact=bool(np.array_equal(y,u)),same_clock_error=float(abs(y-u).max()))
                print('same clock',r['original_window_exact'],r['same_clock_error'],flush=True)
                if not r['original_window_exact']:raise ValueError('window does not reproduce reference')
            error=max(abs(y[level-1::level,0]-u[:,0]))
            assert error<1.e-7
            v=metrics(y,hz*level)
            r['observations'].append(dict(hz=hz*level,cycles=len(y),clock_error_s=float(error),warnings=raw['warnings'],summary=v))
            # The envelope keeps actual maxima on the reference clock.
            win=y[:,4:].reshape(len(u),level,3,6)
            curves.append(np.c_[u[:,0],np.full(len(u),hz*level),win[:,:,:,0].mean(1),win[:,:,:,0].max(1)])
            print(tag,action,level,np.round(v['normal'],4),np.round(v['mean_5ms_N'],4),np.round(v['impulse_Ns'],5),len(raw['warnings']),flush=True)
    np.savetxt(folder/(key+'.csv'),np.vstack(curves),fmt='%.12g',delimiter=',',comments='',header='t,hz,mean_1,mean_2,mean_3,peak_1,peak_2,peak_3')
    (folder/(key+'.json')).write_text(json.dumps(r,indent=2))
if __name__=='__main__':
    if sys.argv[1]=='--internal':run(Path(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),Path(sys.argv[7]))
    else:
        p=argparse.ArgumentParser(description=__doc__)
        p.add_argument('build',type=Path);p.add_argument('trial',type=Path);p.add_argument('action',type=int)
        p.add_argument('--tmp',type=Path);p.add_argument('--span',type=int,default=25,help='milliseconds on each side')
        p.add_argument('--last',type=int,help='end at this action, for a peak straddling a change of command')
        p.add_argument('--coupled',action='store_true',help='B4-only experimental motor discretisation, diagnostic use')
        p.add_argument('--highest',type=int,choices=[16,32,64,128,256],default=64)
        a=p.parse_args()
        if a.span<10:raise ValueError('give enough time for the moving integrals')
        check(a.build.resolve(),a.trial.resolve(),a.action,a.tmp.resolve()if a.tmp else None,a.span,a.coupled,a.last,a.highest)
