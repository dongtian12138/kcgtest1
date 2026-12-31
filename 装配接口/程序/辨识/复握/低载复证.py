"""Independent transfer of the tested TE and C ring force law to the first
A verification after a camera veto. Preserve every other primary action.
Checkpoint replay takes the prior 'deferred' latch from the action log,
not the shoulder or final result. No grade in a checkpoint trial."""
from pathlib import Path
import sys,datetime,os,shutil,json,ctypes
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 续到撤手 import sha,read,once,table,run
def enable(code):
    # The underlying guard is identical, including all relief logic.
    # Gate its radial reference at the moment the renewed verification starts.
    a='                if(flat_finish && turn)nominal=19.6;'
    s=once(code,'inline thread_local bool flat_finish=false;','''inline thread_local bool flat_finish=false;
inline thread_local bool fresh_proof=false;''')
    return once(s,a,'                if(flat_finish && turn && fresh_proof)nominal=19.6;')
def control(code):
    a='        tripod::flat_finish=flat;'
    return once(code,a,a+'''
        tripod::fresh_proof=gap_deferred && j==verification;''')
def launch(d,v):
    prior=d/'重新取证/A';tag='A_L09';pre=prior/tag
    e=d/'定心整程';src=e/'整程'/tag;target=d/'低载复证/A';m=target/'模型'
    header='control/load_guard.hpp';cpp='finish/continuous.cpp';u=d/'终检版/对槽同姿/carry/模型'/header
    assert sha(u)==sha(d/'终检版/恒握/C/模型'/header)
    assert read(v/'恒握/C_L01.json')['paired_ran_as_planned']
    raw=read(prior/'build.json');assert raw['sequence_change']==sha(here/'重新取证.py')
    assert all(sha(prior/'模型'/k)==h for k,h in raw['source'].items())
    gates=table(pre/'trace.csv.gap');p=table(pre/'trace.csv.pair')
    before=next(t for t in p if t['ok']=='1' and t['permission']=='0')
    at=int(before['turn'])+15
    assert at==253 and gates[0]['reacquire']==gates[0]['clear']=='1'
    prev=next(t for t in table(pre/'trace.csv.qualification')if int(t['turn'])==at-15)
    assert prev['prior']==prev['request_support']==prev['stop']==prev['retry']==prev['reverse_count']=='0'
    assert not target.exists() and shutil.disk_usage(d).free>313*2**30
    tmp=target/'来源'/tag;manifest=read(src/'manifest.json');links={}
    for key in ['start/live.mjb','start/arm.mjb','start/carry.npz','pickup/prefix.json','pickup/depth.npz','harness.json','wire_contact.json','finish/request.json']:
        assert manifest[key]==sha(src/key);links[key]=src/key
    saved=pre/('trace.csv.at_'+str(at))
    links['finish/trajectory.csv.at_'+str(at)]=saved
    for name,f in links.items():
        path=tmp/name;path.parent.mkdir(parents=True,exist_ok=True);path.symlink_to(f)
    (tmp/'manifest.json').write_text(json.dumps({k:sha(x)for k,x in links.items()},indent=1)+'\n')
    shutil.copytree(prior/'模型',m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
    (m/header).write_text(enable(u.read_text()))
    original=(m/cpp).read_text()
    c=control(original)
    c=once(c,'        verification=at;','        verification=at;gap_deferred=true;')
    (m/cpp).write_text(c)
    for k in [cpp,header]:raw['source'][k]=raw['changes'][k]=sha(m/k)
    raw.update(probe=sha(Path(__file__)),source_guard=sha(u),parent=sha(prior/'build.json'),first=at)
    (target/'build.json').write_text(json.dumps(raw,indent=1,ensure_ascii=False)+'\n')
    doc=dict(station=at,scored=False,source=sha(saved),repeated_controller=sha(u),earlier_controller=sha(prior/'build.json'),
        branch=sha(target/'build.json'),code=sha(Path(__file__)),compared=sha(pre/'trace.csv.gap'),created=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        rule='apply the existing radial reference only on verification after a contradictory optical reading. No additional sensor or gain.',
        criteria='positive shoulder through release, prior checks, no alarms, peak and window means compared to same grip')
    with (v/'余隙/低载登记.json').open('x')as g:json.dump(doc,g,indent=1);g.write('\n')
    os.chdir(m);run(m,tmp,target/tag,at)
    fn=ctypes.CDLL(None).fflush;fn.argtypes=[ctypes.c_void_p];fn.restype=ctypes.c_int
    if fn(None):raise OSError('native log flush')
    print(table(target/tag/'trace.csv.regrasp'))
if __name__=='__main__':
    assert __debug__;launch(*[Path(k).resolve()for k in sys.argv[1:]])
