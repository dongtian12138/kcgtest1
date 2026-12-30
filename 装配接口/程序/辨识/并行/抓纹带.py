"""Test a geometric grasp change and a light axial support command.
Same shoulder, thread, contacts, nominal gain calibration, noise, time step,
rod and protective trips. A short episode after a veto never produces a pass.
"""
from pathlib import Path
import os,sys,json,hashlib,shutil,subprocess as sp,inspect,time,argparse,csv
import 换握测高 as t
from 换握测高 import parent,base,read,sha,one
from 几何 import prepare,flags
here=Path(__file__).resolve().parent
def edit(cpp):
    cpp=t.adjust(cpp)
    # Use the original L schedule up to the instant of re-registration.
    key='    const auto experiment_clock=std::chrono::steady_clock::now();'
    cpp=one(cpp,key,'''    const int first=at;
    const int pivot=std::stoi(std::getenv("J35_ORIGIN_TURN"));
    const double target_station=std::stod(std::getenv("J35_REGISTRATION_MM"));
    const double light_press=std::stod(std::getenv("J35_COMMAND_N"));
    if(first!=pivot && first!=pivot+12 && first!=pivot+15)throw std::runtime_error("not a test boundary");
    at=pivot;
    if(first==pivot+12){
        std::ifstream ext(std::string(source)+".registers",std::ios::binary);
        ext.exceptions(std::ios::failbit|std::ios::badbit);
        auto get=[&](auto& v){ext.read((char*)&v,sizeof(v));};
        get(retained);get(reversed_sectors);get(repeat_backoff);get(next_supported_test);get(changed_support);
        get(extra_settle);get(prior_support);get(prior_noise);get(challenge_support);get(reverse_next);
        get(reverse_done);get(loaded_drag);get(confirm_once);get(reject_traction);get(early_brake);get(uncertain);get(abort_clear);
    }
'''+key)
    cpp=one(cpp,'    for(int j=at;j<count;j++){','    for(int j=first;j<count;j++){')
    cpp=one(cpp,'        if(j==at+6){\n            if(!release.passed || !torqued || j+15>=count-10)',
            '''        if(j==at+6 || (first>pivot && j==first)){
            if((j==at+6 && (!release.passed || !torqued)) || at+21>=count-10)''')
    cpp=one(cpp,'            torqued=false;release.passed=false;\n        }\n        if(j==at+21){','''            if(j==at+6){torqued=false;release.passed=false;}
        }
        if(j==pivot+12 && first==pivot){
            auto name=std::string(log)+".at_"+std::to_string(j);
            Station(name,false).visit(j,p,memory,a,sensor,wrist,out,daq,bridge,release,clamp,motion);
            std::ofstream ext(name+".registers",std::ios::binary);
            ext.exceptions(std::ios::failbit|std::ios::badbit);
            auto put=[&](auto& v){ext.write((char*)&v,sizeof(v));};
            put(retained);put(reversed_sectors);put(repeat_backoff);put(next_supported_test);put(changed_support);
            put(extra_settle);put(prior_support);put(prior_noise);put(challenge_support);put(reverse_next);
            put(reverse_done);put(loaded_drag);put(confirm_once);put(reject_traction);put(early_brake);put(uncertain);put(abort_clear);
        }
        if(j==at+21){''')
    cpp=one(cpp,'if(j==at+12 && mark.phase==2. && std::getenv("J35_LOWER_BAND"))\n                    mark.chosen=tripod::barrel;',
            '''if(j==at+12 && mark.phase==2. && target_station>0.)mark.chosen=target_station;''')
    cpp=one(cpp,'const double thrust=mode==6?(support?24.:r[3]):0.;',
            '''const double thrust=mode==6?(support?(j==pivot+15?light_press:24.):r[3]):0.;''')
    # Separate the physical grip surface from proximity to the end of travel.
    # The late flat band's allowance remains 26.2. Do not raise a safety limit.
    cpp=one(cpp,'double(mark.high),double(bridge.bad||tripod::saturated(daq.digital))',
            '''double(mark.high && !(j>=pivot+12 && j<=pivot+20 && target_station>tripod::barrel)),
                    double(bridge.bad||tripod::saturated(daq.digital))''')
    cpp=one(cpp,'                load_report=reg.update(rcv);',
            '''                tripod::flat_finish=(j>=pivot+12 && j<=pivot+20 && target_station>tripod::barrel);
                load_report=reg.update(rcv);''')
    cpp=one(cpp,'        if(j==at+28)return;','''        if(j==at+28 || (j==at+21 && std::getenv("J35_SINGLE_TEST")))return;''')
    return cpp
def build(m,w):
    prepare(m,w)
    key='namespace tripod {'
    g=one((m/'control/load_guard.hpp').read_text(),key,key+'\ninline thread_local bool flat_finish=false;')
    g=one(g,'const double allowance=x.late?26.2:27.6;','const double allowance=(x.late||flat_finish)?26.2:27.6;')
    (w/'load_guard.hpp').write_text(g)
    script=inspect.getsource(t.pinned_builder)
    script=one(script,"(w/'probe.cpp').write_text(cpp)","cpp=edit(cpp)\n    (w/'probe.cpp').write_text(cpp)")
    script=one(script,"str(w/'probe.cpp'),str(sdk/", "str(w/'probe.cpp'),*flags(w),str(sdk/")
    scope=dict(vars(parent),flags=flags,edit=edit)
    exec(compile(script,'<same-turn>','exec'),scope)
    return scope['build'](m,w)
def start(m,r,w,opt,restart,once,offset,band,pressure):
    files={f.name:sha(f)for f in [Path(__file__),Path(t.__file__),Path(parent.__file__),*[here/u for u in ('几何.py','相交.cu','并行接口.hpp')]]}
    if opt=='build':
        parent.build=build
        parent.prepare(m,r,w)
        a=read(w/'plan.json')
        a.update(extra=files,device=sha(w/'overlap.o'),guard=sha(w/'load_guard.hpp'))
        (w/'plan.json').write_text(json.dumps(a,indent=1,ensure_ascii=False)+'\n')
        return
    p=w/opt
    if not p.resolve().parent==w or p.exists():raise ValueError('unique new output required')
    a=read(w/'plan.json');at=a['at'];first=at
    assert a['extra']==files and sha(w/'probe.so')==a['lib'] and a['model']==sha(m/'model_provenance.json')
    assert a['manifest']==sha(r/'manifest.json') and a['patched']==sha(w/'probe.cpp') and a['guard']==sha(w/'load_guard.hpp')
    original=r/'finish/request.json';req=read(original)
    assert [x[0]for x in req['actions'][at+21:at+28]]==[2,0,3,0,2,3,12]
    assert 0<=offset<=7.5 and band in (0,24.6,26.6,28.1,29.6,30.1,31.1) and 0<pressure<=24.
    if shutil.disk_usage(w).free<310*2**30:raise OSError('300 GiB reserve')
    p.mkdir();trial=r
    if restart:
        first=at+12 if (restart/f'trace.csv.at_{at+12}.registers').exists() else at+15
        if first==at+12:
            prior=read(restart/'policy.json')
            assert prior['input']==sha(r/'input.json') and prior['offset']==offset and prior['lib']==a['lib']
        else:
            prior=read(restart.parent/'plan.json')
            assert prior['manifest']==a['manifest'] and prior['station']==a['station'] and band<=24.6
            assert read(restart/'run.json')['warnings']==[]
            with (restart/'trace.csv.plan').open()as f:info=list(csv.DictReader(f))
            assert float(info[0]['phase_deg'])==offset and int(info[1]['action'])==first and float(info[1]['sweep_deg'])==17.5
        trial=p/'source';trial.mkdir()
        (trial/'finish').mkdir()
        for f in ('start','harness.json','wire_contact.json'):(trial/f).symlink_to(r/f)
        (trial/'finish/request.json').symlink_to(original)
        for suffix in (['','.registers']if first==at+12 else ['']):
            src=restart/('trace.csv.at_'+str(first)+suffix)
            shutil.copyfile(src,trial/'finish'/('trajectory.csv.at_'+str(first)+suffix))
    env=dict(os.environ,J35_OPEN_PHASE_DEG=str(offset),J35_WINDOW_THREAD='1',
        J35_BEARING_LOG=str(p/'bearing.f64'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        J35_REGISTRATION_MM=str(band),J35_ORIGIN_TURN=str(at),J35_COMMAND_N=str(pressure))
    for k in ('PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_REPLAY_END','F_ORBIT_LEDGER','J35_LOWER_BAND','J35_SINGLE_TEST'):env.pop(k,None)
    if once:env['J35_SINGLE_TEST']='1'
    record=dict(at=at,first=first,name=r.name,trial=opt,station=sha(trial/'finish'/('trajectory.csv.at_'+str(first))),
        input=sha(r/'input.json'),lib=a['lib'],offset=offset,target=band,press=pressure,once=once,scored=False)
    (p/'policy.json').write_text(json.dumps(record,indent=1,ensure_ascii=False)+'\n')
    print(opt,'at',first,band,pressure,offset,flush=True)
    clock=time.monotonic()
    sp.run([sys.executable,'-Bu',Path(parent.__file__).resolve(),'child',m,trial,p,str(first),w/'probe.so'],env=env,cwd=m,check=True)
    result=read(p/'run.json')
    print('inspection',opt,result['decision'],time.monotonic()-clock,flush=True)
    assert not result['warnings']
    assert result['decision'] in ('recorded','guard released','release not verified','insufficient grip reserve','rim unconfirmed','transfer inconclusive','no thread acquisition','unconfirmed decision','reverse request')
if __name__=='__main__':
    if not __debug__:raise SystemExit('no -O allowed')
    p=argparse.ArgumentParser(description=__doc__)
    for x in ('m','r','w'):p.add_argument(x,type=Path)
    p.add_argument('opt');p.add_argument('--from-open',type=Path,dest='restart');p.add_argument('--once',action='store_true')
    p.add_argument('--offset',type=float,default=0.);p.add_argument('--band',type=float,default=29.6);p.add_argument('--pressure',type=float,default=5.)
    a=p.parse_args();start(a.m.resolve(),a.r.resolve(),a.w.resolve(),a.opt,a.restart.resolve()if a.restart else None,a.once,a.offset,a.band,a.pressure)
