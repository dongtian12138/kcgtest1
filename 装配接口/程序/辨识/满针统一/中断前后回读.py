"""Compare a fresh launch to the externally interrupted one. This
reader never supplies a pose, command, sensor packet, or pass condition
to the simulation. A positive protection event must not be omitted."""
from 外部中断存档 import locate,GEN
from 进度 import *
from 封存 import archive,decode

def prefix(path,n):
    digest=hashlib.sha256()
    with path.open('rb')as stream:
        while n>0:
            y=stream.read(min(n,4194304));assert y
            n-=len(y);digest.update(y)
    return digest.hexdigest()

def check(t,final=True):
    home,out=locate(t);c=read(out/'现场.json')
    p,g,o=paths(GEN,t);a=read(out/'登记.json');b=read(o/'登记.json')
    assert not c['scored']and not c['completed']and a['from_tray']and b['from_tray']
    assert c['registration']==sha(out/'登记.json') and c['v']==GEN and c['t']==t
    assert a['started']<c['last_log_utc']<b['started']
    assert {k:r for k,r in a.items()if k!='started'}=={k:r for k,r in b.items()if k!='started'}
    assert sha(o/'设定.toml')==sha(out/'设定.toml')==a['recipe']
    if final:
        assert(p/'manifest.json').exists()and(p/'result.json').exists()
    sources={}
    for item in ['input.json','harness.json','wire_contact.json','pickup/depth.npz','start/live.mjb','start/carry.npz','finish/request.json']:
        f=p/item
        if final or f.exists():
            sources[item]=sha(f)
            assert sources[item]==sha(home/'主试'/item)
    scope=read(out/'信号摘要.json')
    assert sha(home/'压缩清单.json')==scope['index']
    files={}
    for name,r in scope['streams'].items():
        unit,key=name.split('/',1)
        f=({'主试':p,'监测':g}[unit])/key
        n=r['size']
        if not f.is_file() or f.stat().st_size<n:
            if not final:continue
            files[name]=dict(before=n,after=f.stat().st_size if f.is_file()else None,matched=False)
            continue
        h=prefix(f,n)
        files[name]=dict(before=n,matched=h==r['sha'],sha=h)
    new=lines(p/'finish/trajectory.csv.events');old=c['events']
    identity=all(z['matched']for z in files.values())and new[:len(old)]==old
    print(t,len(files),sum(z['matched']for z in files.values()),'raw streams, initial',len(sources),'events',new[:len(old)]==old)
    if final:
        levels=lambda q:sum(int(a['event'])>0 for a in q)
        data=dict(v=GEN,t=t,version=b['program'],ungraded_interruption=sha(out/'现场.json'),source=sha(out/'信号摘要.json'),
           fresh_registration=sha(o/'登记.json'),outcome=read(p/'result.json')['outcome'],
           old_alerts=levels(old),new_alerts=levels(new),initial_events_same=new[:len(old)]==old,
           raw_inputs=sources,streams=files,identical=identity,scored=False,reader=sha(Path(__file__)))
        write(out/'重跑核对.json',data)
    return identity
if __name__=='__main__':assert __debug__;check(sys.argv[1],sys.argv[2]=='complete')
