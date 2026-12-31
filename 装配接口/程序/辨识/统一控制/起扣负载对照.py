"""Replay the *forward* diagnostic station after cancelling the pending
reversal. Cross the two bundled source profiles at the same pre-turn pose.
Do not replay the main trial's post-reversal station as a forward action."""
from pathlib import Path
import sys,os,shutil,datetime,ctypes
from 封版 import sha,read,write
from 续到撤手 import once,run,table
from 比对实参 import report
def prepare(U,v,t):
    home=U/'独立诊断'/v/t;u=home/'顺序';old=u/'模型';q=report/v/'独立起步'
    top=home/'载荷';src=top/'起点'/t;r=read(q/(t+'_时序登记.json'));start=r['station']+15
    actual=table(u/'记录/trace.csv.policy');now=next(x for x in actual if int(x['index'])==start)
    assert float(now['command_deg'])>0 and float(r['prior']['command_deg'])>0
    assert sha(u/'build.json')==r['candidate'] and not top.exists()
    assert read(q/(t+'_时序前缀.json'))['steps']>0
    assert shutil.disk_usage(U).free>307*2**30
    links={};source=u/'原状态'/t
    for name in read(source/'manifest.json'):
        if 'at_'in name:continue
        x=src/name;x.parent.mkdir(exist_ok=True,parents=True);x.symlink_to((source/name).resolve());links[name]=sha(x)
    key='finish/trajectory.csv.at_'+str(start)
    (src/key).symlink_to(u/'记录'/('trace.csv.at_'+str(start)));links[key]=sha(src/key)
    orig=U/v/'新策略/联试整程/整程'/t
    assert links[key]!=sha(orig/key)
    write(src/'manifest.json',links)
    rows=read(src/'finish/request.json')['actions']
    base=next(x for x in rows if x[0]==6)
    change={str(i):[x,y]for i,(x,y)in enumerate(zip(rows[start],base,strict=True))if x!=y}
    assert len(base)==len(rows[start])and set(change)=={'3','4'}
    arms={}
    for arm in ['nominal','low']:
        d=top/arm;m=d/'模型'
        shutil.copytree(old,m,ignore=shutil.ignore_patterns('bin','*.pyc','__pycache__','*.log'))
        (m/'bin').mkdir()
        for p in (old/'bin').glob('*.bvh'):(m/'bin'/p.name).symlink_to(p.resolve())
        b=read(u/'build.json');k='finish/continuous.cpp'
        assert all(sha(m/n)==h for n,h in b['source'].items())
        s=once((m/k).read_text(),'j==at+36','j==at+2')
        if arm=='low':
            anchor='        if(mode==6 && reverse_next){'
            s=once(s,anchor,'''        // Diagnostic use only. The arrival state is from a positive
        // turn with no intervening reversal. Only thrust and gain vary.
        if(j==at && mode==6 && !reverse_next){
            for(int k=0;k<j;k++)if(table[k*COL]==6.){
                r=table+k*COL;
                break;
            }
        }
'''+anchor)
        (m/k).write_text(s);b['source'][k]=b['changes'][k]=sha(m/k);write(d/'build.json',b);arms[arm]=sha(d/'build.json')
    write(q/(t+'_负载登记.json'),dict(version=v,tag=t,station=start,declared=datetime.datetime.now(datetime.timezone.utc).isoformat(),
      post_hoc=True,scored=False,source=sha(Path(__file__)),input=sha(src/'manifest.json'),forward_source=links[key],
      key=key,primary_pose=sha(orig/key),differences=change,builds=arms,previous=sha(q/(t+'_时序结果.json')),
      aim='Reproduce the 12 N forward branch then test 3 N / 0.06 at that exact same post-veto pose. Turn and dwell only.'))
def test(U,v,t,arm):
    home=U/'独立诊断'/v/t/'载荷';m=home/arm/'模型';src=home/'起点'/t
    reg=read(report/v/'独立起步'/(t+'_负载登记.json'))
    assert sha(Path(__file__))==reg['source']and sha(m.parent/'build.json')==reg['builds'][arm]
    assert sha(src/'manifest.json')==reg['input'] and all(sha(src/k)==h for k,h in read(src/'manifest.json').items())
    os.chdir(m);run(m,src,home/arm/'记录',reg['station'])
    flush=ctypes.CDLL(None).fflush;flush.argtypes=[ctypes.c_void_p];flush.restype=ctypes.c_int
    if flush(None):raise OSError('flush')
if __name__=='__main__':
    assert __debug__;x=Path(sys.argv[1]).resolve();v,tag,arm=sys.argv[2:5]
    if arm=='prepare':prepare(x,v,tag)
    else:test(x,v,tag,arm)
