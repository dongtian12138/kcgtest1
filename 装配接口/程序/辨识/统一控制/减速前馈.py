"""One-factor pilot at an observed overload. Retain the installed protection
and all actuator limits. Phase lead replaces the velocity-governor input.
Neither arm enters a release decision. Never count a segment as an assembly.
"""
from pathlib import Path
import os,sys,ctypes,shutil,datetime
from 封版 import ad,sha,read,write
from 续到撤手 import table,once,run
from 比对实参 import report
def lead(s):
    s=once(s,'        double brake_start=-1.;','''        double brake_start=-1.;
        double filtered_peak=-1.;''')
    return once(s,'                    fraction=std::clamp((26.2-tripod::max3(reg.model.risk))/', '''                    const double risk=tripod::max3(reg.model.risk);
                    // The original bend channel has a 45 ms low-pass. Carry
                    // a single one-sided lead into the existing slew governor.
                    if(filtered_peak<0.)filtered_peak=risk;
                    filtered_peak+=dt/(.045+dt)*(risk-filtered_peak);
                    const double trend=risk+std::max(0.,risk-filtered_peak);
                    fraction=std::clamp((26.2-trend)/''')
def prepare(U,v,tag,at):
    root=U/v/'新策略/联试整程';m=root/'A/模型';t=root/'整程'/tag;meta=report/v/'减速对照'
    f=t/'finish';events=table(f/'trajectory.csv.events');prior=next(x for x in table(f/'trajectory.csv.qualification')if int(x['turn'])==at-15)
    assert any(int(x['index'])==at and int(x['event'])==2 for x in events)
    assert all(prior[k]=='0'for k in ('current','request_support','stop','retry','prior','reverse_count'))
    assert prior['condition']==prior['eligible']==prior['above_work']=='1'
    assert not any(int(q['reacquire'])for q in table(f/'trajectory.csv.gap') if int(q['open'])<at)
    assert next(q for q in table(f/'trajectory.csv.regrasp')if int(q['turn'])==at)['repeat']=='0'
    job=U/'减速诊断'/v/tag/str(at);source=job/'来源'/tag
    snapshot=f'finish/trajectory.csv.at_{at}';keys=('start/live.mjb','start/arm.mjb','start/carry.npz','pickup/prefix.json','pickup/depth.npz',
         'harness.json','wire_contact.json','finish/request.json',snapshot)
    assert not job.exists() and shutil.disk_usage(U).free>306*2**30
    record={}
    for k in keys:
        x=t/k;dest=source/k;dest.parent.mkdir(exist_ok=True,parents=True)
        record[k]=sha(x);dest.symlink_to(x)
    write(source/'manifest.json',record)
    base=read(m.parent/'build.json');info={}
    for path in ['original','lead']:
        dst=job/path;model=dst/'模型'
        shutil.copytree(m,model,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc','*.log'))
        (model/'bin').mkdir()
        for geo in (m/'bin').glob('*.bvh'):(model/'bin'/geo.name).symlink_to(geo)
        b=read(m.parent/'build.json')
        assert all(sha(model/n)==h for n,h in b['source'].items())
        k='finish/continuous.cpp';init='    for(int j=at;j<count;j++){'
        code=once((m/k).read_text(),init,init+'\n        if(at>0 && j==at+2)return; // diagnostic pause only')
        if path=='lead':code=lead(code)
        (model/k).write_text(code);b['source'][k]=b['changes'][k]=sha(model/k)
        write(dst/'build.json',b)
        info[path]=dict(build=sha(dst/'build.json'),code=sha(model/k),guard=sha(model/'control/load_guard.hpp'))
    assert info['original']['guard']==info['lead']['guard']==base['source']['control/load_guard.hpp']
    meta.mkdir(parents=True,exist_ok=True)
    write(meta/(tag+'_'+str(at)+'_登记.json'),dict(tag=tag,version=v,station=at,metadata=sha(Path(__file__)),pilot=info,
        source_files=record,condition=sha(t/'input.json'),physical_start=sha(f/f'trajectory.csv.at_{at}'),
        sub=4,source=sha(m.parent/'build.json'),scored=False,source_complete_at_setup=(t/'manifest.json').exists(),
        previous_trial=prior,baseline=sha(source/'manifest.json'),earliest_event=events[0],registered=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        purpose='Reduce peak contact without losing loaded stop. Repeat only the original turn and 250 ms pause. No decision or assembly score.'))
def test(U,v,tag,at,arm):
    h=read(report/v/'减速对照'/(tag+'_'+str(at)+'_登记.json'))
    root=U/'减速诊断'/v/tag/str(at);src=root/'来源'/tag;branch=root/arm;m=branch/'模型'
    assert sha(Path(__file__))==h['metadata'] and h['pilot'][arm]['build']==sha(branch/'build.json')
    assert all(sha(src/n)==w for n,w in h['source_files'].items())
    assert all(sha(m/n)==w for n,w in read(branch/'build.json')['source'].items())
    os.chdir(m);run(m,src,branch/'记录',at)
    flush=ctypes.CDLL(None).fflush;flush.argtypes=[ctypes.c_void_p];flush.restype=ctypes.c_int
    if flush(None):raise OSError('flush')
    print(table(branch/'记录/trace.csv.events'))
if __name__=='__main__':
    assert __debug__;u=Path(sys.argv[1]).resolve();v,t=sys.argv[2:4];at=int(sys.argv[4])
    if sys.argv[5]=='prepare':prepare(u,v,t,at)
    else:test(u,v,t,at,sys.argv[5])
