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
    factor=int(policy[-1]) if policy.startswith('加密') else 1
    if factor>1:
        import inspect
        assert factor in (2,4)
        script=inspect.getsource(test.trial)
        before='m.opt.timestep=arm.opt.timestep=1./7680'
        assert script.count(before)==1
        exec(compile(script.replace(before,before+'/'+str(factor)),'<deterministic step audit>','exec'),test.__dict__)
    dest=test.B/tag
    op=argparse.Namespace(tag=tag,case=n,turns=11 if cases[idx][1]==133 else 12,at=at,resume=parent,
         loose=loose,orbit=orbit,policy='L',fault=None,passive=False,diagnostic=None,experiment=None,probe='K')
    if not (dest/'status.json').exists():test.trial(op)
    assert read(dest/'pilot.json')['参数']==vars(op)
    if factor==1:assert sha(dest/station.name)==sha(station)
    else:
        import struct
        s1=station.read_bytes();s2=(dest/station.name).read_bytes()
        assert len(s1)==len(s2)
        src_clock,dst_clock=struct.unpack('<i',s1[8:12])[0],struct.unpack('<i',s2[8:12])[0]
        assert dst_clock==src_clock*factor
        # State and random generators are unchanged. Only 3 integer clocks scale.
        changes=[k for k in range(len(s1)) if s1[k]!=s2[k]]
        assert len(changes)<=12,changes
        save(dest/'时钟.json',{'hz':dst_clock,'parent':sha(station),'bytes_changed':changes})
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
