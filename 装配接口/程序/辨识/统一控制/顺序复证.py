"""Require a positive transfer estimate *before* the independent verifying
motion. Earlier work may trigger a camera check, never a reason to skip a
later regrasp. Existing work limits, grip reserve and optomechanics retained."""
from pathlib import Path
import sys,os,ctypes,shutil,datetime
from 封版 import sha,write,read
from 同握复证 import run,table,once
from 重新复握 import continue_after_no_work
from 比对实参 import report
def ordered(s):
    s=once(s,'''            const bool opposite=verification<0 && prior && ok && complete;
            const bool retry=ordinary || opposite;''','''            // Earlier work and close images still trigger a camera veto.
            // A new force test must follow the first accepted transfer.
            const bool retry=ordinary;''')
    s=once(s,"<<ordinary<<','<<opposite<<','<<second","<<ordinary<<','<<0<<','<<second")
    s=once(s,'            }else if(opposite && !second)uncertain=true;', '            }')
    s=once(s,'}else if(ok && verification<0 && !opposite && views!=0){','}else if(ok && verification<0 && views!=0){')
    return s
def motion(s):return ordered(continue_after_no_work(s))
def restore(s):
    # Each restored flag below must be confirmed in the original decisions.
    # Only the local bench uses 'at'. The original starts at the tray.
    return once(s,'    std::vector<double> scheduled;', '''    std::vector<double> scheduled;
    if(at>0){
        if(at<15 || shoulder!=at)throw std::runtime_error("no prior flat grip");
        previous_work=at-15;
    }''')
def stop(s):
    k='    for(int j=at;j<count;j++){'
    return once(s,k,k+'''
        if(at>0 && !torqued && j==at+51)return; // unscored bench horizon''')
def launch(U,v,tag):
    u=U/v/'新策略/联试整程';src=(u/'A/模型').resolve();t=u/'整程'/tag
    area=U/'同握'/v/tag;dst=area/'ordered';m=dst/'模型';doc=report/v/'同握'/tag
    result=read(t/'result.json');h=read(t/'manifest.json')
    for k in ['regrasp','qualification','pair','gap','events','forces']:
        f='finish/trajectory.csv.'+k;assert h[f]==sha(t/f)
    assert not result['checks']['seat_reaction_seen']and result['hold']['stop_normal_sum_N']==[0.,0.]
    prefix=t/'finish/trajectory.csv';data=lambda k:table(Path(str(prefix)+'.'+k))
    last=data('pair')[-1];at=int(last['turn']);prior=data('qualification')[-2]
    assert last['opposite']==last['permission']==last['prior_work']=='1'and last['regular']=='0'
    assert int(prior['turn'])==at-15 and prior['condition']==prior['eligible']==prior['above_work']=='1'
    assert all(prior[k]=='0'for k in ('current','prior','request_support','stop','retry','reverse_count'))
    assert all(x['reacquire']=='0'for x in data('gap'))and not data('events')
    assert not dst.exists()and not(doc/'顺序登记.json').exists() and shutil.disk_usage(U).free>306*2**30
    doc.mkdir(parents=True,exist_ok=True)
    k='finish/continuous.cpp';snapshot=f'finish/trajectory.csv.at_{at}';assert h[snapshot]==sha(t/snapshot)
    shutil.copytree(src,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc','*.log'))
    (m/'bin').mkdir()
    for p in (src/'bin').glob('*.bvh'):(m/'bin'/p.name).symlink_to(p)
    b=read(src.parent/'build.json');assert all(sha(m/n)==j for n,j in b['source'].items())
    (m/k).write_text(stop(restore(motion((src/k).read_text()))))
    b['source'][k]=b['changes'][k]=sha(m/k);write(dst/'build.json',b)
    write(doc/'顺序登记.json',dict(version=v,case=tag,from_tray=False,counts_toward_success=False,station=at,trial_manifest=sha(t/'manifest.json'),
      start=h[snapshot],primary_result=sha(t/'result.json'),guard=sha(m/'control/load_guard.hpp'),branch=sha(dst/'build.json'),
      source=sha(Path(__file__)),renew=sha(Path(__file__).with_name('重新复握.py')),registered=datetime.datetime.now(datetime.timezone.utc).isoformat(),
      change='First acceptance must be followed by a new measured grip. Observe physical contact and release. Invalidate stale evidence.'))
    os.chdir(m);run(m,t,dst/'记录',at)
    flush=ctypes.CDLL(None).fflush;flush.argtypes=[ctypes.c_void_p];flush.restype=ctypes.c_int
    if flush(None):raise OSError('flush')
    print(table(dst/'记录/trace.csv.regrasp'))
if __name__=='__main__':assert __debug__;launch(Path(sys.argv[1]).resolve(),*sys.argv[2:4])
