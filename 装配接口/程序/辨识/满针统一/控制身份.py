"""Small comparison key for the controller only. This is distinct from
the complete assembled project identity in each registered full run."""
from 公用 import canonical,spec
from functools import lru_cache
@lru_cache(None)
def assembly_files(v):return spec(v)["assembly"]
def components(v,program):
    base=assembly_files(v)
    return dict(program=program['program'],regulator=program.get('regulator',base['control/load_guard.hpp']),
                optics=program.get('optics',{k:base[k]for k in ('finish/光学接口.py','finish/外环角观测.py')if k in base}))
def identity(v,program):return canonical(components(v,program))
def registered(v):
    assembly=assembly_files(v)
    return identity(v,{'program':assembly['finish/continuous.cpp']})
