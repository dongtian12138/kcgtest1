"""Only closed, independently graded and displayed runs are eligible.
The unmodified hold observer sees the exact full original stream, including
its time origin. Never synthesize a sample, splice a pilot or skip a suffix.
Only a temporary decoded COPY goes in RAM. The verified archive stays on disk.
"""
from 公用 import *
from contextlib import contextmanager
import tempfile
motion=frozenset({'主试/harness.f64','主试/finish/m2_steps.f64','主试/finish/trajectory.csv'} |
                 {'主试/finish/trajectory.csv.'+k for k in ('mesh','poses','guard','allocation','sensing')})
required=frozenset('主试/finish/'+f for f in ('m2_steps.f64','trajectory.csv.guard','trajectory.csv.sensing',
                                              'trajectory.csv.poses','trajectory.csv.mesh'))

@contextmanager
def references(v,t):
    from 封存 import archive,decode
    p,m,o=paths(v,t);catalog=D/v/'存储'/t/'清单.json'
    links={p/k.split('/',1)[1]:k for k in required}
    restored={};seen={}
    memory=Path('/dev/shm')
    with tempfile.TemporaryDirectory(dir=memory,prefix='c128-stream-') as root:
        def resolve(f):
            # The simulator, numerical states and the observer are not
            # redirected. Only the hash-identified reference file is read.
            if f in restored:return restored[f]
            if f not in links or f.is_file():return f
            key=links[f];r=read(catalog)[key]
            assert r['rel']==str(f.relative_to(D/v)) and D/v/r['rel']==f
            assert sha(p/'manifest.json')==read(o/'原生复核.json')['manifest']
            assert r['sha']==read(p/'manifest.json')[key.split('/',1)[1]]
            free=int(next(a for a in Path('/proc/meminfo').read_text().splitlines()if a.startswith('MemAvailable:')).split()[1])*1024
            assert free-r['size']>9*2**30 and shutil.disk_usage(memory).free-r['size']>2*2**30
            target=Path(root)/f.name
            with target.open('xb')as sink:decode(archive,r,sink)
            assert target.stat().st_size==r['size'] and sha(target)==r['sha']
            os.chmod(target,0o400)
            restored[f]=target;seen[key]=dict(size=r['size'],sha=r['sha'])
            return target
        yield resolve,seen
        for key,record in seen.items():
            original=p/key.split('/',1)[1]
            assert sha(restored[original])==record['sha']
    assert not Path(root).exists()

def audit(v,t):
    # Archived positive controls can be validated without rerunning
    # dynamics. A real hold must still match all eight streams.
    from 封存 import sample
    import numpy as np
    p,m,o=paths(v,t)
    pack=read(o/'保持60秒.json')
    assert pack['observed']and pack['result']==sha(O/v/'延长'/(t+'.json'))
    record=read(O/v/'延长'/(t+'.json'))
    manifest=read(p/'manifest.json')
    with references(v,t)as (readback,seen):
        for k in sorted(required):
            path=p/k.split('/',1)[1]
            full=readback(path)
            assert sha(full)==manifest[str(path.relative_to(p))]
            f='thread.f64' if path.name=='m2_steps.f64' else path.name.replace('trajectory.csv.','trace.csv.')
            item=record['streams'][f]
            width={'thread.f64':18,'trace.csv.poses':31,'trace.csv.mesh':4,
                   'trace.csv.sensing':14,'trace.csv.guard':78}[f]
            q=np.memmap(full,'<f8','r').reshape(-1,width)
            a=sample(v,t,'延长/'+f,width)
            n=item['common'];assert n>0 and item['matched']
            assert np.array_equal(q[-n:].view('u8'),a[:n].view('u8'))
            assert hashlib.sha256(memoryview(q[-n:])).hexdigest()==item['sha']==item['source']
            del q,a
    assert set(seen)==required
    print('full originals restored and original hold overlaps checked',v,t,len(seen),sum(x['size']for x in seen.values()))
if __name__=='__main__':assert __debug__;audit(*sys.argv[1:])
