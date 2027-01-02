"""Independent distance reader for complete, geometrically inconclusive
trajectories. Does not write native results or replace original bounds."""
from 进度 import *
import inspect
import 整程换指核验 as native
def measure(v,t,start,end):
    p,g,o=paths(v,t);doc=read(o/'整程.json')
    assert not doc['short_verified'] and doc['original']=='INCOMPLETE'
    assert [k for k,e in doc['checks'].items()if not e]==['sampled_geometry_clear']
    assert doc['record']==sha(p/'result.json')and not (o/'保持60秒.json').exists()
    before=sha(o/'整程.json')
    src=inspect.getsource(native.inspect_span)
    key="and c['short_verified']";assert src.count(key)==1
    src=src.replace(key,"and c['original']=='INCOMPLETE' and not c['short_verified']")
    src=src.replace("score=False,origin=","score=False,grade_unchanged=True,parent_reader=sha(parent),origin=")
    assert sha(p/'clearance.json')==read(p/'manifest.json')['clearance.json']
    assert src.count("c['geometry']['min_gap_mm']")==1
    src=src.replace("c['geometry']['min_gap_mm']","read(p/'clearance.json')['min_gap_mm']")
    ctx=dict(vars(native),__file__=__file__,parent=Path(native.__file__))
    exec(compile(src,'<distance only>','exec'),ctx)
    ctx['inspect_span'](v,t,start,end)
    assert sha(o/'整程.json')==before and sha(p/'result.json')==doc['record']
if __name__=='__main__':assert __debug__;measure(*sys.argv[1:3],*map(int,sys.argv[3:]))
