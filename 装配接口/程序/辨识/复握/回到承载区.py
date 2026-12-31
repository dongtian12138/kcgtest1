"""One preregistered local control experiment. The incoming phase is
measured at the start of an active stroke, and again when open. Recover
the previous closure pose relative to the exterior land (not the loaded
deformed pose). No force or optical clearance decision is overridden.
"""
from pathlib import Path
import json,sys,os,datetime,shutil,ctypes
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 续到撤手 import run,once,read,sha,table
def camera(s):
    s=once(s,'    def sample(a,pose,angle,line,which,clock):','''    from 外环配准 import angle as register
    from 后环测高 import points
    origin,basis,_,_=fit_rim(points(empty,CENTER),True)
    axes=np.eye(4);axes[:3,:3]=basis;axes[:3,3]=origin
    def sample(a,pose,angle,line,which,clock):''')
    return once(s,"            imgs={k:acquire(k,cable,4800+which)for k in optics}",'''            if which<0:
                start=time.perf_counter()
                raw=acquire('wrist',cable,7000-which)
                scan=register(raw,empty,CENTER,axes,profile[0],fit_rim,rays)
                code=0
                if scan['why']=='measured'and scan['sector_delta']<=.5:
                    code=int(round(2*scan['angle']))+1
                scan.update(clock=clock,frame=-which,code=code,sensor_and_fit_s=time.perf_counter()-start)
                with (out/'phase.jsonl').open('a')as file:file.write(json.dumps(scan,allow_nan=False)+'\\n')
                np.savez_compressed(out/('phase_'+str(-which)+'.npz'),z=raw[0],rays=raw[1],matrix=raw[2])
                return code
            imgs={k:acquire(k,cable,4800+which)for k in optics}''')
def program(s):
    s=once(s,'    std::vector<double> scheduled;','''    // recover also marks the end of an ordinary brake ramp. A completed
    // measured transfer after that ramp remains eligible for phase alignment.
    int ramp_end=-1;
    int clock_turn=-1,open_phase=0,first_phase=0,registered_turn=-1;
    double origin_roll=0.,used_arc=0.;
    std::ofstream phases(std::string(log)+".clock");
    phases<<"old,opening,closing,old_roll_rad,window_rad,domain,delta_deg,shift_deg,available"<<std::setprecision(16)<<std::endl;
    std::vector<double> scheduled;''')
    s=once(s,'    for(int j=at;j<count;j++){','''    for(int j=at;j<count;j++){
        // Diagnostic end after the hand has opened for the second time.
        if(at && j==at+21)return;''')
    s=once(s,'                        stop=true;recover=true;m[0]=6.;\n                    }else if(loss>.12',
              '                        stop=true;recover=true;m[0]=6.;ramp_end=j;\n                    }else if(loss>.12')
    key='            window_start=channel.center+sense*.5*r[7]*rad;'
    s=once(s,key,key+'''
            if(sense>0. && clock_turn>=0 && j==clock_turn+8 && previous_work==clock_turn &&
                !reg.active && !reverse_next && !reverse_done && (!recover || ramp_end==clock_turn) && j+7<count-10){
                const double net=.5*(open_phase-first_phase);
                const double v=(window_start-origin_roll)/rad+net;
                const double shift=v-45.*std::floor(v/45.);
                const double domain=r[7],remain=domain-shift;
                if(first_phase>0 && open_phase>0 && std::remainder(net,45.)>1. &&
                   remain>=12.+5.5 && table[(j+7)*COL]==6. && table[(j+7)*COL+2]==domain){
                    registered_turn=j+7;
                    used_arc=shift;
                }
                phases<<clock_turn<<','<<first_phase<<','<<open_phase<<','<<origin_roll<<','<<window_start
                      <<','<<domain<<','<<net<<','<<(registered_turn==j+7?used_arc:0.)<<','
                      <<(registered_turn==j+7?remain:domain)<<std::endl;
                if(registered_turn==j+7)window_start-=used_arc*rad;
            }''')
    # The original waveform and the 5.5 degree reserve are maintained.
    s=once(s,'const bool reserve=envelope>=r[2]-last_unload[10];',
        'const bool reserve=envelope>=r[2]-last_unload[10]-(registered_turn==j?used_arc:0.);')
    s=once(s,'const double room=plan[2]-out[COL*release.station+16];',
        'const double room=plan[2]-out[COL*release.station+16]-(registered_turn==release.station?used_arc:0.);')
    key='            ledger.observe(p,f,j==count-1&&i>=N-3*p.sys.hz);'
    return once(s,key,'''            if(support && flat && i+1==p.sys.hz/30 && !reg.active && !bridge.bad){
                if(!depth_camera)throw std::runtime_error("missing camera");
                clock_turn=j;origin_roll=twist_start;open_phase=0;
                first_phase=depth_camera(d->qpos,d->mocap_pos,d->mocap_quat,p.wire.y,-(2*j+1),d->time);
                if(first_phase<0)throw std::runtime_error("missing phase");
            }
            if(open_test && j==clock_turn+5 && i+1==N-p.sys.hz/2){
                open_phase=depth_camera(d->qpos,d->mocap_pos,d->mocap_quat,p.wire.y,-(2*j+2),d->time);
                if(open_phase<0)throw std::runtime_error("missing second phase");
            }
'''+key)
def launch(d,v):
    tag='C_L01';ref=d/'终检版/静置/C';old=ref/'模型';dst=d/'随环复位/C';m=dst/'模型'
    base=ref/tag;trial=ref/'来源'/tag
    saved=read(base/'receipt.json');doc=read(ref/'build.json')
    assert saved['build']==sha(ref/'build.json')and saved['source']==sha(trial/'manifest.json')and saved['station']==118
    assert not saved['scored'] and all(sha(old/k)==s for k,s in doc['source'].items())
    assert sha(base/'trace.csv.at_118')==sha(trial/'finish/trajectory.csv.at_118')
    obs=v/'随环/校准/current.json';test=read(obs)
    assert test['observation']==sha(here/'外环配准.py') and not test['active']
    assert test['records'][0]['selected']is not None and test['records'][1]['selected']is None
    assert not (dst/tag).exists()and shutil.disk_usage(d).free>312*2**30
    proposal={'finish/光学接口.py':camera((old/'finish/光学接口.py').read_text()),
              'finish/外环配准.py':(here/'外环配准.py').read_text(),'finish/continuous.cpp':program((old/'finish/continuous.cpp').read_text())}
    if not m.exists():
        shutil.copytree(old,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
        for k,x in proposal.items():
            p=m/k;p.write_text(x)
            doc['source'][k]=doc['changes'][k]=sha(p)
        doc.update(repeat_pose=sha(Path(__file__)),source_trial=sha(ref/'build.json'),paired_depth=sha(obs),local_only=True)
        (dst/'build.json').write_text(json.dumps(doc,ensure_ascii=False,indent=1)+'\n')
    current=read(dst/'build.json')
    assert current['repeat_pose']==sha(Path(__file__))and all(sha(m/k)==s for k,s in current['source'].items())
    assert {k for k,s in current['source'].items()if read(ref/'build.json')['source'].get(k)!=s}==set(proposal)
    assert all((m/k).read_text()==x for k,x in proposal.items())
    path=v/'随环/回握登记.json';entry=dict(tag=tag,unissued=sha(v/'随环/未发指令.json'),source=sha(base/'receipt.json'),entry=sha(base/'trace.csv.at_118'),
        control=sha(dst/'build.json'),program=current['repeat_pose'],method=sha(here/'外环配准.py'),basis=sha(obs),scored=False,
        first=118,issue_at=126,measure_from=133,through=138,terms=sorted(proposal),
        purpose='Recover the preceding exterior contact phase. Compare retained progress after opening, not commanded rotation.',
        criterion='More retained feed in the new grip, no higher maximum across the new approach through opening, no added fixture contact or guard events. Do not change release.',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat())
    if path.exists():
        a=read(path);assert a==dict(entry,time=a['time'])
    else:
        with path.open('x')as g:json.dump(entry,g,indent=1,ensure_ascii=False);g.write('\n')
    os.chdir(m);run(m,trial,dst/tag,118)
    f=ctypes.CDLL(None).fflush;f.argtypes=[ctypes.c_void_p];f.restype=ctypes.c_int
    assert f(None)==0
    print(table(dst/tag/'trace.csv.clock'),table(dst/tag/'trace.csv.regrasp'))
if __name__=='__main__':
    assert __debug__;launch(*[Path(k).resolve()for k in sys.argv[1:3]])
