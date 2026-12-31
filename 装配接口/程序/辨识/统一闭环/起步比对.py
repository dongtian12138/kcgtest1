"""Compare completed pickup and search data against the same independent
tray starts of V10. Granular exceptions are elapsed wall time and the
associated metadata/inventory hashes. Keep the original hashes as well."""
from 支点 import *
def trial(u,v,t):
    root=lambda name:u/name/'新策略/联试整程/整程'/t
    previous=root('V10');candidate=root(v);info=BASE.parent/v
    files=read(previous/'manifest.json');old=read(BASE/'地面/整程'/(t+'.json'))
    assert old['receipt']['trial_manifest']==sha(previous/'manifest.json')
    keep={p:val for p,val in files.items() if p.startswith(('pickup/','start/'))}
    latest={n:sha(candidate/n)for n in keep}
    shape={x.relative_to(candidate).as_posix() for k in ['pickup','start'] for x in (candidate/k).rglob('*') if x.is_file()}
    assert shape==set(keep)
    different=[k for k in keep if latest[k]!=keep[k]]
    assert set(different)<={'pickup/history.csv','pickup/index.json','pickup/prefix.json','start/start.json'}
    for m in [previous,candidate]:
        start=read(m/'start/start.json')
        assert start['prefix']==sha(m/'pickup/index.json')
        for k,d in read(m/'pickup/index.json').items():
            assert d==(keep if m==previous else latest)['pickup/'+k]
    normalized=[]
    for f in (previous,candidate):
        with (f/'pickup/history.csv').open()as g:arr=list(csv.DictReader(g))
        for r in arr:
            assert float(r.pop('wall'))>=0 and None not in r
        pick=read(f/'pickup/prefix.json');assert pick.pop('seconds')>=0
        seek=read(f/'start/start.json');assert seek.pop('prefix')==sha(f/'pickup/index.json')
        assert seek['log'].pop('wall_s')>=0
        normalized.append(canonical([arr,pick,seek]))
    assert normalized[0]==normalized[1]
    ledger={'matched':{x:y for x,y in keep.items() if x not in different},
        'wall_time_metadata':{x:[keep[x],latest[x]]for x in different},'normalized':normalized[0]}
    for f in ['start/carry.npz','start/entry.csv','start/live.mjb','start/arm.mjb','start/packets.npz','start/poses.npy','pickup/coordinates.npz','pickup/depth.npz']:assert f in ledger['matched']
    inputs=read(info/'实参.json');r=next(x for x in inputs['data']if x['name']==t)
    assert r['fresh'] and r['pickup']['raw']==latest['pickup/depth.npz']and r['route']['packets']==latest['start/packets.npz']
    assert r['plan']['raw']==sha(candidate/'finish/request.json') and read(candidate/'finish/request.json')['initial']==latest['start/carry.npz']
    record=dict(name=t,program=sha(Path(__file__)),source=sha(BASE/'地面/整程'/(t+'.json')),
         input=sha(info/'装载实测'/(t+'.json')),current_input=r['input'],fresh=True,
         exception='Wall-clock only in history.wall, prefix.seconds, start.log.wall_s; index hashes also recomputed. No changes to simulation time or state.',**ledger)
    write(info/'入场比对'/(t+'.json'),record)
    print(t,len(ledger['matched']),'files equal,',len(different),'timing metadata only')
if __name__=='__main__':
    assert __debug__
    u=Path(sys.argv[1]).resolve();v=sys.argv[2]
    for e in read(BASE.parent/v/'统一登记.json')['cases']:trial(u,v,e['tag'])
