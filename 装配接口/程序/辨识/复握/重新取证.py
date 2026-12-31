"""Require a fresh pair of gripping witnesses if both depth observations
still see a positive separation. A local episode is not a standalone trial.
The first corrective episode is limited to the original verification and
up to three new forward grasps, or an earlier stop or real departure.
"""
from pathlib import Path
import os,sys,shutil,ctypes,datetime,json
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 续到撤手 import sha,once,run,read,table
def camera(s):
    s=once(s,'    def sample(a,pose,angle,line,which,clock):','''    from 双侧余隙 import test as contradiction
    def sample(a,pose,angle,line,which,clock):''')
    key='            time_read=time.perf_counter()-start'
    s=once(s,key,'''            original,clear,confirmed=contradiction(evidence,signal[1])
            if original!=compatible:raise RuntimeError("unexpected optical decision")
            compatible=confirmed
'''+key)
    s=once(s,'compatible=compatible,cost_s=time_read','compatible=compatible,prior=original,clear=clear,depth_step=signal[1],cost_s=time_read')
    s=once(s,'            return 1 if compatible else 0','            return 2 if clear else (1 if compatible else 0)')
    return s
def control(s):
    # Code 2 is strictly a contradiction. Code 0 also covers unknown data.
    s=once(s,'    int verification=-1,views=-2;','''    int verification=-1,views=-2;
    bool gap_deferred=false,positive_gap=false;
    std::ofstream gap_log(std::string(log)+".gap");
    gap_log<<"open,reacquire,repeated,clear,alarm,reliable,work,permit"<<std::endl;''')
    s=once(s,'views=-2;moving_estimate=0.;','views=-2;positive_gap=false;moving_estimate=0.;')
    key='                if(views<0)throw std::runtime_error("optical reconstruction failed");'
    s=once(s,key,key+'''
                positive_gap=views==2;
                if(positive_gap)views=0;''')
    key='            if(opposite && !second)uncertain=true;'
    s=once(s,key,'''            // Reopen the search only on two positive gap measurements,
            // a fully valid transfer, useful work and available actions.
            // Neither an unseen surface nor elapsed time can authorize this.
            const bool renew=retry && positive_gap && complete && !reg.active &&
                !bridge.bad && !gap_deferred && j+16<count-10;
            gap_log<<j<<','<<renew<<','<<retry<<','<<positive_gap<<','<<reg.active<<','<<valid<<','<<work<<','<<second<<std::endl;
            if(renew){
                verification=-1;previous_work=-1;gap_deferred=true;
                release.passed=false;torqued=false;
            }else if(opposite && !second)uncertain=true;''')
    s=once(s,'            if(ok && verification<0 && !opposite){','''            if(renew){
                // Keep next_supported_test, all guard latches, measured
                // uncertainty and the original physical time history.
            }else if(ok && verification<0 && !opposite){''')
    return s
def resume(s):
    key='    std::vector<double> scheduled;'
    s=once(s,key,key+'''
    if(at>0){
        if(at<7 || shoulder!=at)throw std::runtime_error("not a recorded shoulder verification");
        verification=at;
        scheduled.assign(table,table+count*COL);
        double* v=scheduled.data()+verification*COL;
        constexpr double span=12.+5.5;
        if(v[0]!=6. || v[2]<span || scheduled[(at-7)*COL+7]<span)throw std::runtime_error("insufficient room");
        v[1]*=std::sqrt(span/v[2]);v[2]=span;
        table=scheduled.data();
    }''')
    key='    for(int j=at;j<count;j++){'
    s=once(s,key,key+'''
        if(at>0 && !torqued && j==at+51)return; // unscored episode endpoint only''')
    return s
def prepare(m,src,episode):
    a=read(src.parent/'build.json')
    assert all(sha(src/k)==v for k,v in a['source'].items())
    assert not m.exists()
    shutil.copytree(src,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
    key='finish/continuous.cpp';api='finish/光学接口.py';rule='finish/双侧余隙.py'
    c=control((m/key).read_text())
    (m/key).write_text(resume(c)if episode else c)
    (m/api).write_text(camera((m/api).read_text()))
    shutil.copyfile(here/'双侧余隙.py',m/rule)
    for k in (key,api,rule):a['source'][k]=a['changes'][k]=sha(m/k)
    a.update(gap_parent=sha(src.parent/'build.json'),camera_rule=sha(here/'双侧余隙.py'),
        sequence_change=sha(Path(__file__)),from_verification=episode)
    (m.parent/'build.json').write_text(json.dumps(a,indent=1,ensure_ascii=False)+'\n')
def launch(z,v):
    d=z/'新策略';e=d/'定心整程';tag='A_L09';trial=e/'整程'/tag;src=e/'A/模型'
    path=d/'重新取证/A';m=path/'模型';a=read(v/'定心验证/地面/整程/A_L09.json')
    file=v/'余隙/只读复核.json';tests=read(file)
    assert tests['code']==sha(here/'双侧余隙.py')
    assert all(t['physical']==t['updated']for t in tests['current'])
    assert tests['current'][-1]['motion']==sha(v/'定心验证/地面/整程/A_L09.json')
    assert a['grade']=='INCOMPLETE' and not a['mechanical_observation']and not a['checks']['seat_reaction_seen']
    assert a['receipt']['trial_manifest']==sha(trial/'manifest.json')
    before=a['regrasp'][-2];at=int(before['turn'])+15
    assert at==223 and before['original']=='1'and before['repeat']==before['release']=='0'
    assert int(before['open'])+10==at
    assert int(table(trial/'finish/trajectory.csv.shoulder')[-1]['measure'])+3==at
    last=a['qualification'][-2]
    assert last['request_support']==last['reverse_count']==last['stop']==last['retry']=='0'
    assert not a['events']and last['eligible']=='1'
    assert shutil.disk_usage(e).free>315*2**30
    if not m.exists():prepare(m,src,True)
    meta=read(path/'build.json');assert meta['sequence_change']==sha(Path(__file__))
    assert all(sha(m/k)==x for k,x in meta['source'].items())
    o=v/'余隙/试验登记.json';contract=dict(trial=tag,first=at,source=sha(trial/'manifest.json'),preceding=sha(file),
       scored=False,same_episode=True,code=sha(Path(__file__)),control=sha(path/'build.json'),
       old_grasp=sha(trial/'finish/trajectory.csv.at_223'),original_decision=before,
       aim='same physical prefix through opening at 228; reject its false release; require two new complementary witnesses before withdrawal',
       limit='one renewal only, up to three additional primary grips; any protection, blind veto, sensor or travel stop retained',
       registered=datetime.datetime.now(datetime.timezone.utc).isoformat())
    if not o.exists():o.write_text(json.dumps(contract,indent=1,ensure_ascii=False)+'\n')
    assert read(o)['control']==contract['control']
    os.chdir(m);run(m,trial,path/tag,at)
    fn=ctypes.CDLL(None).fflush;fn.argtypes=[ctypes.c_void_p];fn.restype=ctypes.c_int
    if fn(None):raise OSError('history flush')
    print(table(path/tag/'trace.csv.regrasp'))
if __name__=='__main__':assert __debug__;launch(*[Path(k).resolve()for k in sys.argv[1:3]])
