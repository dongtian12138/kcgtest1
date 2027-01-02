"""Single-job preflight for our local P experiments, not an autonomous queue.
Count the tray launcher once even during CPU-only vision; account jointly
for in-flight logs. Physical criteria and the existing guard are unchanged."""
from 进度 import *
G=2**30
def size(root):
    try:return sum(f.stat().st_blocks*512 for f in root.rglob('*') if f.is_file() and not f.is_symlink())/G
    except FileNotFoundError:return 0.
def active():
    rows=[]
    for cmd in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            pid=int(cmd.parent.name)
            if pid==os.getpid()or cmd.stat().st_uid!=os.getuid():continue
            a=[os.fsdecode(i) for i in cmd.read_bytes().split(b'\0') if i]
            if not a or not Path(a[0]).name.startswith('python'):continue
            if not (cmd.parent/'cwd').resolve().is_relative_to(W):continue
            args=[i for i in a[1:]if not i.startswith('-')]
            if not args:continue
            kind=Path(args[0]).name
            left=.75
            if kind in ('运行.py','离手.py'):
                v,t=args[1:3];p,g,_=paths(v,t)
                if kind=='运行.py':left=max(0.,5.5-size(p)-size(g))
                else:left=max(0.,1.25-size(D/v/'延长'/t))
            elif kind=='试段.py'and args[1]=='launch':
                v,t=args[2],args[4]
                if args[3]=='gate_readback' and args[5]==args[6]:left=.20
            elif kind in ('停转与确认.py','轴系短段.py','交接后段预检.py','换轴保护接续.py')and args[1]in ('launch','begin'):
                v,t='RAM','pilot';left=.1
            else:continue
            rows.append(dict(phase=kind,trial=t,v=v,cores=sorted(os.sched_getaffinity(pid)),reserve_GiB=left))
        except (FileNotFoundError,ProcessLookupError,PermissionError,IndexError):continue
    return rows
def watch(kind):
    assert kind in ('short','main','hold','observer')
    capacity=dict(short=.75,main=5.5,hold=1.25,observer=.20)[kind]
    rows=active();free=shutil.disk_usage(D).free/G
    ram=int(next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')).split()[1])/2**20
    budget=304+capacity+sum(r['reserve_GiB']for r in rows)
    use={i for r in rows for i in r['cores']}
    vacant=[(i,i+1)for i in (2,4,6,8,10)if i not in use and i+1 not in use]
    ok=bool(vacant and len(rows)<3 and ram>=10. and free>max(budget,307 if kind=='short'else 304+capacity))
    return dict(ready=ok,kind=kind,disk_GiB=round(free,3),projected_floor_GiB=round(free-budget+304,3),
       free_RAM_GiB=round(ram,3),live=rows,unused_physical_pairs=vacant,at=now())
if __name__=='__main__':
    assert __debug__;row=watch(sys.argv[1]);print(json.dumps(row,ensure_ascii=False))
    if len(sys.argv)>2:
        assert sys.argv[2]=='require' and row['ready']
        if len(sys.argv)>3:assert tuple(map(int,sys.argv[3].split(',')))in row['unused_physical_pairs']
