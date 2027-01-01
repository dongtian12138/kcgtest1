"""Registered L profiles supply only scenery, external travel envelope and
noise calibration. Neither record labels nor a trajectory are policy inputs."""
from 公用 import *
import time
def item(t):
    if t.startswith('C_H'):
        from 独立来料 import supply
        source,case,_=supply(t)
        lab,qual,key,old,original=item(source)
        # This path supplies *only* hardware, duty, orbit setup and noise.
        # Do not change the baseline manifest or relabel its old measurements.
        return lab,qual,str(case['id'])+'_edge',old,original
    n=int(t[-2:]);assert t==f'C_L{n:02d}'and 1<=n<=32
    with (L/'结果/逐次核验摘要.csv').open(encoding='utf-8-sig') as file:
        vals={tuple(y[1:4]) for y in csv.reader(file)if y[0]==t[-2:]}
    (lab,qual,key),=vals
    assert [lab,qual,key]in read(L/'辨识/登记.json')['项目']
    path=L/'辨识/运行'/lab/qual/key
    old=read(path/'input.json')
    assert old['sub']==4 and old['policy']=='L'
    assert old['source']['finish/evaluate.py']==sha(B/'finish/evaluate.py')
    assert old['scene']['condition']==read(L/'条件/协议.json')['inputs'][qual]['tag']
    return lab,qual,key,path,old
def configuration(v,t):
    lab,qual,key,old,b=item(t)
    ctl=(D/v/'控制.toml').read_text()
    if qual!='原条件':
        ref=tomllib.loads(ctl)
        assert ctl.count('white_force = 0.10')==1
        ctl=ctl.replace('white_force = 0.10','white_force = '+str(b['settings']['seek']['white_force']))
        assert tomllib.loads(ctl)['seek']['white_force']==read(L/'条件/协议.json')['inputs'][qual]['sigma_N']
    return common(ctl,b['settings']['cell'])
def target(v,t):
    if t.startswith('C_H'):
        from 独立来料 import target_from
        return target_from(v,t,target)
    m=cmodel(v);z=spec(v);u,g,q=paths(v,t)
    lab,qual,key,old,b=item(t);c=read(L/'baseline.json')['cases'][key]
    assert b['scene']['id']==c['id'] and b['scene']['mode']==('earth_' if lab=='地面' else 'iss_')+c['supply']+'_dress'
    profile=configuration(v,t);settings=tomllib.loads(profile)
    movement=canonical({f:settings[f]for f in ('seek','turn')})
    r=dict(version=v,experiment=t,program=z['root'],lock=sha(O/v/'定版.json'),lab=lab,case=key,quality=qual,scene=b['scene'],
        task=settings['cell'],motion=movement,controller=sha(m/'finish/continuous.cpp'),guard=sha(m/'control/load_guard.hpp'),
        original=sha(old/'input.json'),nominal=sha(m/'model_provenance.json'),harness=sha(old/'harness.json'),
        log=sha(L/'辨识/登记.json'),assessment=sha(m/'finish/evaluate.py'),rig=sha(m/'data/grasp.xml'),
        contact=sha(m/'physics/coupling.hpp'),recipe=hashlib.sha256(profile.encode()).hexdigest(),from_tray=True)
    return r,profile,c,old
def environment(meter):
    e=clean_env()
    e.update(J35_LOG=str(meter),J35_BEARING_LOG=str(meter/'bearing.f64'),J35_CAMERA_LOG=str(meter/'camera'),
      J35_REPLAY_DISPLAY=str(W/'交付件/校正双环境/回放数据'))
    if fifth(meter.parent.parent.name):e['J599_INLET_TRACE']=str(meter/'inlet.f64')
    return e
def start(v,t):
    # Reserve 5.5 GiB for one fresh log on top of the 304 GiB live
    # cutoff. The completed full-pin ground and orbital logs occupy
    # about 3.6 to 4.4 GiB. This gate only controls disk admission.
    # Keep the RAM check, 300 GiB user floor and live cutoff unchanged.
    safety(D,309.5)
    r,cfg,case,old=target(v,t);m=cmodel(v);u,g,o=paths(v,t)
    assert not u.exists()and not g.exists() and not o.exists()
    g.mkdir(parents=True);(g/'camera').mkdir();o.mkdir(parents=True)
    file=o/'设定.toml';file.write_text(cfg)
    r.update(started=now(),script=sha(Path(__file__)),common=sha(HERE/'公用.py'))
    write(g/'registration.json',r);write(o/'登记.json',r)
    args=[sys.executable,'-Bu',m/'main.py','--policy','L','--condition',r['scene']['condition'],'--settings',file,
          '--id',str(case['id']),'--supply',case['supply'],'--sub','4','--out',u,'--layout','assist','--cores','32']
    if r['lab']=='轨道':args.append('--orbit')
    print(v,t,r['lab'],r['quality'],r['case'],'tray',r['controller'],flush=True)
    assert sha(file)==r['recipe']
    with u.with_suffix('.log').open('x')as log, (u.with_suffix('.ndjson')).open('x')as stream:
        proc=sp.Popen(args,cwd=m,env=environment(g),stdout=log,stderr=sp.STDOUT)
        while proc.poll()is None:
            disk=shutil.disk_usage(u.parent).free/2**30;ram=int(next(x for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')).split()[1])/2**20
            stream.write(json.dumps([now(),disk,ram])+'\n');stream.flush()
            if disk<304.0 or ram<4.5:
                print('resource guard',disk,ram,proc.pid,flush=True)
                # If available, ask the private GPU supervisor to stop just this client.
                pipe=os.environ.get('CUDA_MPS_PIPE_DIRECTORY','')
                if pipe.startswith('/tmp/c128-alone.'):
                    ps=sp.check_output(['nvidia-cuda-mps-control'],input='ps\n',text=True)
                    for line in ps.splitlines():
                        x=line.split()
                        if len(x)>3 and x[0]==str(proc.pid):
                            sp.run(['nvidia-cuda-mps-control'],input=f'terminate_client {x[2]} {proc.pid}\n',text=True,check=True)
                proc.terminate();proc.wait();raise MemoryError('stopped only this run')
            try:proc.wait(timeout=15 if disk>309. else 2)
            except sp.TimeoutExpired:pass
    print('exit',proc.returncode)
    if (u/'result.json').exists():print(read(u/'result.json')['outcome'],flush=True)
    assert proc.returncode==0 and (u/'manifest.json').exists()
    verify_inputs(v,t)
def verify_inputs(v,t):
    r,cfg,case,old=target(v,t);m=cmodel(v);u,g,o=paths(v,t);s=read(o/'登记.json')
    assert r=={k:s[k]for k in r} and read(g/'registration.json')==s
    a=read(u/'input.json')
    assert not any(a[k]for k in ['entry_only','pickup_only','branch','parent','from_grasp','reuse'])
    assert a['scene']==r['scene']and a['policy']=='L'and a['sub']==4
    assert a['settings']==tomllib.loads(cfg)
    assert all(sha(m/k)==val for k,val in a['source'].items())
    assert sha(u/'harness.json')==r['harness'] or read(u/'harness.json')==read(old/'harness.json')
    h=read(u/'harness.json')
    assert h['core_count']==32 and h['nodes']==33 and h['bridge_hz']==1000
    print(t,'registered input, provider, controls, full-pin and harness checked')
if __name__=='__main__':assert __debug__;globals()[sys.argv[1]](*sys.argv[2:])
