"""Small comparison key for the controller only. This is distinct from
the complete assembled project identity in each registered full run."""
from 公用 import canonical,spec
from functools import lru_cache
@lru_cache(None)
def locked(v):return spec(v)
def assembly_files(v):return locked(v)["assembly"]
def components(v,program):
    base=assembly_files(v)
    key=dict(program=program['program'],regulator=program.get('regulator',base['control/load_guard.hpp']),
                optics=program.get('optics',{k:base[k]for k in ('finish/光学接口.py','finish/外环角观测.py')if k in base}))
    # The earlier key omitted the unchanged handoff. Keep historical
    # identities stable, but qualify versions that change this control.
    frame=(locked(v).get('promoted')or {}).get('frame')
    if frame:
        assert base[frame['source']]==frame['applied']
        key['handoff']=frame['applied']
    return key
def identity(v,program):return canonical(components(v,program))
def registered(v):
    assembly=assembly_files(v)
    return identity(v,{'program':assembly['finish/continuous.cpp']})
