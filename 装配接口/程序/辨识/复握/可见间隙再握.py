"""One extra grasp at a two-view-confirmed positive gap. The wrist image
comes from that same acquisition. A second re-index is diagnostic only and
cannot authorize withdrawal. Exact prefix and all original stops required.
"""
from pathlib import Path
import os,sys,json,datetime,ctypes,shutil
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 续到撤手 import run,sha,table,read,once
TAG='TE_L09'
def edit_observer(s):
    key='    def sample(a,pose,angle,line,which,clock):'
    s=once(s,key,'''    from 腕机估角 import wrap
    last_phase={}
'''+key+'''
        if which<=-50000:return last_phase.pop(-50000-which,-1)
''')
    key='            evidence=assess(empty,imgs,CENTER,fit_rim,profile,signal)'
    s=once(s,key,'''            received=time.perf_counter()
'''+key+'''
            obs=list(evidence['readings'].values())
            confirmed=len(obs)==2 and all(r['status']=='gap'and r['minimum_mm']>r['margin_mm']
                            and r['center_mm']>r['margin_mm']for r in obs)
            # A visible gap may request another grip. It cannot grant release.
            phase=scan(imgs['wrist'],empty,CENTER,axes,profile[0],fit_rim,rays) if confirmed else {}
            code=0
            if phase.get('why')=='measured' and phase['sector_delta']<=.5:
                code=int(round(2*phase['angle']))+1
            last_phase[which]=code
            with (out/'open_angle.jsonl').open('a')as stream:
                stream.write(json.dumps(dict(read=which,clock=clock,confirmed=confirmed,code=code,observed=phase,
                     wall_processing_s=time.perf_counter()-received),allow_nan=False)+'\\n')''')
    return s
def edit(s,phase,prior):
    s=once(s,'    std::vector<double> scheduled;','''    int extra=-1,phase_after=0;
    double realign=0.;
    constexpr double previous_setpoint='''+repr(phase)+''';
    constexpr int previous_phase='''+str(prior)+''';
    std::ofstream next_log(std::string(log)+".reindex");
    next_log<<"open,code,advance,previous,shift,available,chosen,proof"<<std::setprecision(16)<<std::endl;
    std::vector<double> scheduled;''')
    key='            if(verification>=0 && j==verification-7 && sense>0. && view_turn==verification-15){'
    s=once(s,key,'''            if(extra>=0 && j==extra-7){
                if(sense<=0. || realign<0. || realign+table[extra*COL+2]>r[7]+1.e-8)
                    throw std::runtime_error("outside measured wrist corridor");
                window_start-=rad*realign;
                const auto axis=tripod::apply({0.,0.,window_start},tripod::n[1]);
                for(int k=0;k<2;k++)aim_side[k]=axis[k]*paired_shift;
            }
'''+key)
    key='                if(views<0)throw std::runtime_error("optical reconstruction failed");'
    s=once(s,key,key+'''
                if(views==0 && extra<0){
                    // Obtain an already computed observation, never re-render.
                    phase_after=depth_camera(d->qpos,d->mocap_pos,d->mocap_quat,p.wire.y,-50000-j,d->time);
                    if(phase_after<0)throw std::runtime_error("no matching exposure");
                }''')
    s=once(s,'const bool second=retry && valid','const bool second=extra<0 && retry && valid')
    key='                release.passed=second;\n                torqued=second;'
    s=once(s,key,key+'''
                // Extra action only after stable transfer and positive work
                // on the previous grip, visible residual gap, and resolvable
                // progress of the previous sector, never an arbitrary retry.
                if(extra<0 && !second && !ok && views==0 && phase_after>0 && valid && robust && work &&
                   !ambiguous && !uncertain && !altered_probe && !reject_traction && !reg.active &&
                   !bridge.bad && j+16<count-10){
                    const double progress=std::remainder(.5*(phase_after-previous_phase),45.);
                    realign=previous_setpoint+progress;
                    auto* vv=scheduled.data()+(j+10)*COL;
                    const double available=scheduled[(j+3)*COL+7]-realign;
                    const double next=std::min({17.5,available,vv[2]});
                    const double reserve=last_unload[10];
                    if(progress>3. && progress<=table[verification*COL+2] && realign>=0. &&
                       next>=reserve+3.75 && vv[0]==6. && scheduled[(j+3)*COL]==3.){
                        extra=j+10;verification=extra;
                        vv[1]*=std::sqrt(next/vv[2]);vv[2]=next;
                        next_log<<j<<','<<phase_after<<','<<progress<<','<<previous_setpoint<<','<<realign
                               <<','<<available<<','<<next<<','<<reserve<<std::endl;
                    }
                }''')
    return s
def launch(e,v):
    q=e/'对槽同姿';root=q/'follow';src=q/'carry/模型';m=root/'模型'
    a=read(src.parent/'build.json');base=q/'carry'/TAG;helper=e/'对槽/TE'/TAG
    assert all(sha(src/k)==h for k,h in a['source'].items())
    assert not root.exists() and shutil.disk_usage(e).free>313*2**30
    r,=table(helper/'trace.csv.reset');t=read(v/'对槽/恢复核对.json');assert t['same']
    assert int(r['open'])>0 and r['method']=='60'
    shutil.copytree(src,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
    f=m/'finish/continuous.cpp';f.write_text(edit(f.read_text(),float(r['inward_deg']),int(r['open'])))
    f=m/'finish/光学接口.py';f.write_text(edit_observer(f.read_text()))
    for k in ['finish/continuous.cpp','finish/光学接口.py']:a['source'][k]=a['changes'][k]=sha(m/k)
    a.update(reindex=sha(Path(__file__)),parent_controller=sha(src.parent/'build.json'))
    (root/'build.json').write_text(json.dumps(a,indent=1,ensure_ascii=False)+'\n')
    doc=dict(trial=TAG,first=223,from_grasp=True,scored=False,same_state=sha(q/'来源'/TAG/'finish/trajectory.csv.at_223'),
        plan='one extra opening-indexed grip only on a confirmed positive axial gap, reserve unchanged, no withdrawal authority',
        evidence=sha(v/'对槽/再握槽位.json'),before=sha(base/'receipt.json'),implementation=a['reindex'],build=sha(root/'build.json'),
        registered=datetime.datetime.now(datetime.timezone.utc).isoformat())
    with (v/'对槽/再握登记.json').open('x')as stream:json.dump(doc,stream,indent=1);stream.write('\n')
    os.chdir(m);run(m,q/'来源'/TAG,root/TAG,223)
    fn=ctypes.CDLL(None).fflush;fn.argtypes=[ctypes.c_void_p];fn.restype=ctypes.c_int
    if fn(None):raise OSError('native output')
    print(table(root/TAG/'trace.csv.regrasp'))
if __name__=='__main__':
    assert __debug__;launch(*[Path(k).resolve()for k in sys.argv[1:3]])
