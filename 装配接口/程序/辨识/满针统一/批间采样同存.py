"""Lossless prefixes for a newly closed version, only after its grade
and original checks exist. No launch routine imports this tool."""
from 进度 import *
from 封存 import trial
from 存档复用 import merge

def finish(v,t):
    p,g,o=trial(v,t)
    log=read(o/'整程.json')
    assert log['registered']==sha(o/'登记.json')
    assert not log['short_verified']or (o/'保持60秒.json').exists()
    start=read(o/'登记.json')
    assert start['from_tray']and start['program']==spec(v)['root']
    assert sha(p/'manifest.json')==read(o/'实际装载.json')['manifest']
    keep={k:sha(p/k)for k in ('input.json','result.json','manifest.json')}
    previous=[]
    # Only direct files may serve as prefix bytes, never chained tails.
    for path in sorted(D.glob('P*/存储/'+t+'/清单.json')):
        old=path.parts[-4]
        if not (50<=int(old[1:])<int(v[1:])):continue
        proof=O/old/'记录'/t
        if not (proof/'整程.json').is_file() or not (proof/'原生复核.json').is_file():continue
        data=read(path)
        if not any(r['method']=='diff-zstd' for r in data.values()):continue
        reg=read(proof/'登记.json')
        if not all(reg.get(k)==start.get(k)for k in ('nominal','lab','case','quality','scene','harness','contact','assessment','rig')):continue
        trial(old,t)
        previous.append(old)
    if previous:merge(v,t,*previous)
    print(t,'direct sources considered',previous)
    assert all(sha(p/k)==a for k,a in keep.items())
if __name__=='__main__':assert __debug__;finish(*sys.argv[1:])
