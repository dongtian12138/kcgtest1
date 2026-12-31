"""A 100 ms equipment-timing diagnostic from the verified loaded hold.
Delay only the queue between wrist target generation and arm tracking
at the transition, preserving the sensors and all protective interlocks.
Never used to grade a trial, tune physics, or provide online measurements."""
from 试段 import *
from 指令 import once

def compile_test(base,folder):
    # Same local binary interface as the short-test compiler.
    name=folder/'dwell.cpp';so=folder/'dwell.so'
    code=(base/'slice.cpp').read_text()
    hook='        for(int i=0;i<N;i++){'
    code=once(code,hook,'''        static_assert(sizeof(LoadTest)==608 && sizeof(GripReserve)==608);
        static_assert(sizeof(bool)==1 && sizeof(int)==4);
        static_assert(sizeof(transfer_j::Evidence)==32);
        static_assert(offsetof(transfer_j::Evidence,pause)==6);
        static_assert(offsetof(transfer_j::Evidence,lever)==8);
        if(!consolidate || j!=at || mode!=0 || p.sys.hz!=7680)throw std::runtime_error("expected a hold");
        const int wait=std::stoi(std::getenv("J35_TEST_SEND_LATENCY_STEPS"));
        if(wait<0||wait>64)throw std::runtime_error("timing test interval");
        std::array<Vec,65> send{};
'''+hook)
    k='                if(!p.servo.update(d->ctrl,target))throw std::runtime_error("arm travel");'
    code=once(code,k,'''                send[i%65]=target;
                // The preceding command is held while the first target is
                // in flight. On protection no queued target is applied.
                if(i>=wait && !p.servo.update(d->ctrl,send[(i-wait)%65]))throw std::runtime_error("arm travel");''')
    k='            if(stop)break;'
    code=once(code,k,'''            if(i+1==p.sys.hz/10)return;
'''+k)
    stock=read(base/'build.json')
    assert stock['bounded']==sha(base/'slice.cpp')
    sdk=Path(mj.__file__).resolve().parent;m=cmodel('P52');f=m/'finish'
    if not so.exists():
        name.write_text(code)
        sp.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-fno-gnu-unique','-Wl,-Bsymbolic',
            '-I'+str(base),'-I'+str(f),'-O3','-ffp-contract=off','-I'+str(sdk/'include'),'-I'+str(m/'physics'),'-I'+str(m/'control'),
            name,sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),*flags(f),'-o',so],check=True)
    assert code==name.read_text()
    return so

def one(mode,lag):
    assert __debug__ and mode.isidentifier() and 0<=lag<=64
    folder=D/'P52/交接时序'/mode
    out=folder/f'lag_{lag:02d}'
    out.mkdir()
    source=D/'P52/卸载段/swivel/shared_duty/pulse_speed/C_L01_194_198/C_L01'
    os.environ.update(J35_LAST_SLICE='194',J35_SLICE='0',J35_TEST_SEND_LATENCY_STEPS=str(lag))
    call(cmodel('P52'),source,out,194,folder/'dwell.so')
def run(mode,delays):
    assert mode.isidentifier()and all(0<=i<=64 for i in delays)
    root=D/'P52/卸载段/swivel/shared_duty/pulse_speed/C_L01_194_198'
    source=root/'C_L01';old=root/'记录';j=194
    sig=read(root/'登记.json')
    file=source/'finish/trajectory.csv.at_194'
    for f in [file,Path(str(file)+'.ctrl')]:assert sha(f)==sig['inputs'][f.name]
    assert read(O/'P54/末段卸载复核.json')['from_hold']['pair_min']==128
    base=tool('P52',mode).parent;meta=read(base/'build.json')
    if mode=='pulse_speed':assert meta==sig['program']
    folder=D/'P52/交接时序'/mode
    folder.mkdir(parents=True,exist_ok=True)
    lib=compile_test(base,folder)
    safety(D,306)
    doc=dict(scored=False,scope='hold onset only; additional command transport delay, not a hardware calibration',
        inputs=sha(root/'登记.json'),station=sha(file),auxiliary=sha(Path(str(file)+'.ctrl')),clock=7680,adjusted='arm command queue only',
        controller=meta,fixture=sha(lib),instrument=sha(folder/'dwell.cpp'),reader=sha(Path(__file__)),runs={})
    for lag in sorted(set([0,*delays])):
        out=folder/f'lag_{lag:02d}'
        if not (out/'run.json').exists():
            # The binary logger retains a thread-local file stream; a fresh
            # process per case prevents observations from crossing paths.
            sp.run([sys.executable,'-B',Path(__file__).resolve(),'one',mode,str(lag)],check=True)
        assert not read(out/'run.json')['warnings']
        # First demonstrate the isolated control with no timing change.
        hist={}
        for label,dim,stride in [('2.f64',22,1),('thread.f64',18,1),('trace.csv.guard',78,32),
             ('trace.csv.sensing',14,32),('trace.csv.poses',31,1),('trace.csv.mesh',4,1)]:
            k=raw(out/label,dim);assert len(k)==768//stride
            ref=raw(old/label,dim)[:len(k)]
            mask=(ref.view('u8')!=k.view('u8')).any(1)
            if mode=='pulse_speed'and lag==0:assert not mask.any(),label
            hist[label]=dict(sha=sha(out/label),n=len(k),common=int(np.argmax(mask))if mask.any()else len(k))
        h=raw(out/'thread.f64',18);q=raw(out/'2.f64',22);w=raw(out/'trace.csv.guard',78)
        risk=np.max(w[:,58:61],axis=1)
        entry=dict(delay_ms=lag*1000/7680,equal=hist,alert=lines(out/'trace.csv.events'),
            measured=risk.tolist(),true_peak=q[:,[19,13,7]].max(0).tolist(),
            over30_ms=np.count_nonzero(q[:,[19,13,7]].max(1)>30)*1000/7680,
            stop_min_N=h[:,10].min(),pairs_min=int(h[:,13].min()))
        # The ring angle is state element 29. Avoid treating a column of
        # the contact recorder as an angle.
        poses=raw(out/'trace.csv.poses',31)
        entry['ring_delta_deg']=math.degrees(poses[-1,30]-poses[0,30])
        doc['runs'][str(lag)]=entry
        print(mode,lag,'events',len(entry['alert']),'first4',np.round(risk[:4],4),'over ms',round(entry['over30_ms'],3))
    write(O/'P54/交接时序'/(mode+'.json'),doc)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='one':one(sys.argv[2],int(sys.argv[3]))
    else:run(sys.argv[1],list(map(int,sys.argv[2:])))
