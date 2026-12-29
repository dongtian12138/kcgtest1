"""Single development branch from a sealed physical+control state. Excluded from tray trials."""
from 起点 import *
import argparse, time
cases=[(1844,133,'触高',False,False,''),(1844,133,'触高放宽',True,False,'放宽'),
       (1846,148,'触高另件',False,False,'另件'),(1844,133,'触高轨道',False,True,'轨道')]
def branch(policy,idx,start=None):
    n,at,parent,loose,orbit,suffix=cases[idx]
    assert policy.isidentifier()
    tag=policy+'_'+str(idx)
    src=SRC if policy=='L' else T/'策略'/policy
    sys.path[:0]=[str(src),str(src/'finish'),str(L/'研究')]
    import drive,native,physics.build_surface,twin.dynamics,schedule
    from schedule import adaptive
    import 闭环 as test
    test.S=src;test.B=T/'预验'
    assert test.drive.work==src/'finish'
    if start is not None:
        at=start;tag+='_'+str(at)
    station=T/'接续'/parent/('trajectory.csv.at_'+str(at))
    ref=L/'审查/开发记录'/('弹性原控'+suffix)
    if start is None:assert sha(station)==read(ref/'接触转换.json')['起点状态']
    test.space=lambda: checkspace()
    dest=test.B/tag
    op=argparse.Namespace(tag=tag,case=n,turns=11 if cases[idx][1]==133 else 12,at=at,resume=parent,
         loose=loose,orbit=orbit,policy='L',fault=None,passive=False,diagnostic=None,experiment=None,probe='K')
    if not (dest/'status.json').exists():test.trial(op)
    assert read(dest/'pilot.json')['参数']==vars(op)
    assert sha(dest/station.name)==sha(station)
    if policy=='L' and start is None:
        hashes=read(ref/'记录指纹.json')
        diff=[f for f,h in hashes.items() if f not in ['pilot.json','status.json'] and
              (not (dest/f).is_file() or sha(dest/f)!=h)]
        print('primary streams',len(hashes)-2,'different',diff)
        save(W/'结果'/('同起点'+str(idx)+'.json'),dict(起点=sha(station),相同流数=len(hashes)-2-len(diff),差异=diff))
        assert not diff
def checkspace():
    if shutil.disk_usage(W).free<311*(1<<30):raise OSError('storage reserve')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('policy');p.add_argument('idx',type=int);p.add_argument('--start',type=int)
    branch(**vars(p.parse_args()))
