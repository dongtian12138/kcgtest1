"""Keep the bridge reserve observer live until the proof starts.

Two different grips must supply (i) a full L acceptance and (ii) an
independent loaded work measurement. The permission may use the opposite
order only after two valid work tests on the measured shoulder, with the
second one itself earning a positive vote. The original dual view veto,
safety and force targets remain. No scan chooses the stronger of windows.
"""
from pathlib import Path
import sys,json,os,shutil,ctypes
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 几何 import once
from 同起点 import read,sha,table
from 续到撤手 import run
def make(src,dest):
    ref=read(src.parent/'build.json');assert ref['horizon']is None
    assert shutil.disk_usage(src).free>311*2**30 and not dest.exists()
    for k,v in ref['source'].items():assert sha(src/k)==v,k
    shutil.copytree(src,dest,ignore=shutil.ignore_patterns('bin','*.pyc','__pycache__'))
    f=dest/'finish/continuous.cpp'
    s=once(f.read_text(),'    int shoulder=-1;','''    int shoulder=-1,previous_work=-1;
    if(at && mark.high && mark.bearing && mark.chosen==26.6)shoulder=at;
    std::ofstream pairs(std::string(log)+".pair");
    pairs<<"open,turn,step,moving,stationary,prior_work,work,ok,regular,opposite,permission"<<std::setprecision(16)<<std::endl;
    double moving_estimate=0.;''')
    # Original samples at 240 Hz; never include the commanded test or opening.
    key='                reserve_guard.add(bridge.smooth);'
    s=once(s,key,key+'''
                moving_estimate=reserve_guard.balanced(bridge.band());''')
    key='            if(mode==6&&delivered&&!check.active){'
    s=once(s,key,'''            // Use the existing post-turn quiet time. The last 24 bridge
            // packets immediately preceding the probe define its reserve.
            // Keep the original moving estimate for the diagnosis.
            if(delivered && mode==0 && j==shoulder+1 && shoulder>=0 && j>0 &&
               table[(j-1)*COL]==6. && table[(j-1)*COL+2]>0. && !reg.active)
                reserve_guard.add(bridge.smooth);
'''+key)
    key='        if(j>=3)channels.application=0.;'
    s=once(s,key,'''        if(verification>=0 && j==verification-2 && shoulder!=verification)
            throw std::runtime_error("transfer inconclusive");
'''+key)
    s=once(s,'reserve_guard={};early_brake=false;motion.begin();',
           'views=-2;moving_estimate=0.;reserve_guard={};early_brake=false;motion.begin();')
    key='            if(open_test && verification>=0 && j==verification+5 && i+1==N-p.sys.hz/2){'
    s=once(s,key,'''            if(open_test && i+1==N-p.sys.hz/2 &&
               ((verification>=0 && j==verification+5) ||
                (previous_work>=0 && release.station==previous_work+15 &&
                 release.station==shoulder && release.armed && high_work()))){''')
    i=s.index('            // Leave both original logs intact.')
    h=s.index('                if(j+16>=count-10',i)
    s=s[:i]+'''            const bool ordinary=verification>=0 && release.station==verification;
            const bool complete=valid && robust && !ambiguous && work &&
                                !altered_probe && !reject_traction && !uncertain;
            const bool prior=previous_work>=0 && release.station==previous_work+15 && release.station==shoulder;
            const bool opposite=verification<0 && prior && ok && complete;
            const bool retry=ordinary || opposite;
            const bool second=retry && complete && views==1;
            decisions<<j<<','<<release.station<<','<<ok<<','<<retry<<','<<valid<<','<<robust
                    <<','<<work<<','<<ambiguous<<','<<views<<','<<second<<std::endl;
            pairs<<j<<','<<release.station<<','<<step<<','<<moving_estimate<<','<<reserve_guard.balanced(band)
                 <<','<<prior<<','<<complete<<','<<ok<<','<<ordinary<<','<<opposite<<','<<second<<std::endl;
            previous_work=complete && !ok && release.station==shoulder?release.station:-1;
            if(opposite && !second)uncertain=true;
            if(ok && verification<0 && !opposite){
'''+s[h:]
    f.write_text(s)
    ref.update(pair_parent=sha(src.parent/'build.json'),pair_source=sha(Path(__file__)))
    ref['source']['finish/continuous.cpp']=ref['changes']['finish/continuous.cpp']=sha(f)
    for k,h in ref['source'].items():assert sha(dest/k)==h
    (dest.parent/'build.json').write_text(json.dumps(ref,indent=1,ensure_ascii=False)+'\n')
def pilot(z,tag):
    v=tag.split('_')[0];e=z/'新策略/终检版';p=e/'提前'/v/tag
    prem=read(p/'receipt.json');gates=table(p/'trace.csv.regrasp')
    first=next(q for q in gates if q['valid']==q['work']==q['balanced']=='1')
    pivot=int(first['turn'])
    assert first['original']=='0'
    assert all(int(q['release'])==0 and int(q['original'])==0 for q in gates if int(q['turn'])<pivot)
    for q in table(p/'trace.csv.qualification'):
        if int(q['turn'])<pivot:assert all(q[k]=='0'for k in ('retry','stop','request_support','reverse_count'))
    assert not any(int(q['index'])<pivot for q in table(p/'trace.csv.events'))
    t=z/'记录'/tag if (z/'记录'/tag).is_dir()else e/'整程'/tag
    assert prem['build']==sha(p.parent/'build.json')and prem['source']==sha(t/'manifest.json')
    dest=e/'静置'/v;model=dest/'模型';tmp=dest/'来源'/tag
    source=z/'新策略/提前整程'/v/'模型'
    if not source.is_dir():
        from 提前承载 import make as precursor
        source.parent.mkdir(exist_ok=True,parents=True)
        precursor(e/v/'模型',source,False)
    if not model.exists():make(source,model)
    doc=read(model.parent/'build.json')
    assert doc['pair_source']==sha(Path(__file__))
    for k,h in doc['source'].items():assert sha(model/k)==h
    paths={};index=read(t/'manifest.json')
    for name in ['start/live.mjb','start/arm.mjb','start/carry.npz','pickup/prefix.json','pickup/depth.npz','harness.json','wire_contact.json','finish/request.json']:
        assert sha(t/name)==index[name]
        paths[name]=t/name
    paths[f'finish/trajectory.csv.at_{pivot}']=p/f'trace.csv.at_{pivot}'
    for key,file in paths.items():
        link=tmp/key;link.parent.mkdir(exist_ok=True,parents=True)
        if not link.exists():link.symlink_to(file)
        assert link.resolve()==file
    (tmp/'manifest.json').write_text(json.dumps({k:sha(n)for k,n in paths.items()},indent=1)+'\n')
    if not (dest/tag/'receipt.json').exists():
        os.chdir(model)
        run(model,tmp,dest/tag,pivot)
        flush=ctypes.CDLL(None).fflush;flush.argtypes=[ctypes.c_void_p];flush.restype=ctypes.c_int
        if flush(None):raise OSError('force history flush')
    print(table(dest/tag/'trace.csv.pair'))
if __name__=='__main__':
    assert __debug__;pilot(Path(sys.argv[1]).resolve(),sys.argv[2])
