"""Compare the complete registered assembly, including object sections.
The two physics adapters are never edited during this comparison."""
from 进度 import *
from 控制身份 import registered
import difflib
def compare(u,v):
    a,b=spec(u),spec(v);assert a['baseline']==b['baseline'] and a['settings']==b['settings']
    assert a['bench']==b['bench'] and a['reference']==b['reference']
    keys=set(a['assembly'])|set(b['assembly'])
    diff=sorted(x for x in keys if a['assembly'].get(x)!=b['assembly'].get(x))
    if (u,v)==('P65','P66'):assert set(diff)-{'finish/overlap.o'}=={'finish/continuous.cpp'}
    sections={}
    for f in ['.text','.nv_fatbin']:
        def get(x):
            p=cmodel(x)/'finish/overlap.o'
            data=sp.check_output(['objcopy','--dump-section',f+'=/dev/stdout',p,'/dev/null'])
            assert len(data)>1000
            return dict(bytes=len(data),sha=hashlib.sha256(data).hexdigest())
        sections[f]=get(u);assert sections[f]==get(v)
    src='finish/continuous.cpp'
    left=(cmodel(u)/src).read_text();right=(cmodel(v)/src).read_text()
    if (u,v)==('P65','P66'):
        from 松力先抬 import recovery
        assert recovery(left)==right
    changes=''.join(difflib.unified_diff(left.splitlines(True),right.splitlines(True),u+'/'+src,v+'/'+src, n=4))
    dest=O/v/('相对'+u+'.diff')
    dest.write_text(changes)
    data=dict(before=registered(u),after=registered(v),u=u,v=v,source=sha(Path(__file__)),
       earlier=sha(O/u/'定版.json'),current=sha(O/v/'定版.json'),diff=diff,comparison=sha(dest),
       matching_sections=sections,configuration=a['settings'],benchmark=a['bench'],reference=a['reference'],
       native=a['assembly']['finish/evaluate.py'],model=a['baseline'])
    write(O/v/('相对'+u+'.json'),data)
    print(u,v,diff)
if __name__=='__main__':assert __debug__;compare(*sys.argv[1:])
