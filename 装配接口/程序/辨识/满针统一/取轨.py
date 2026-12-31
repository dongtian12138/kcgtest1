"""Reuse the calibrated L frame recorder on the actual physical path."""
from 公用 import *
from 台位 import item
from 取证 import extract
def main(v,t):
    p,g,o=paths(v,t);m=cmodel(v)
    rec=read(o/'实际装载.json')
    assert rec['program']==spec(v)['root']and rec['manifest']==sha(p/'manifest.json')
    orig=item(t);lab,quality,k=orig[:3]
    d=dict(lab=lab,quality=quality,case=k,controller=sha(m/'control/load_guard.hpp'),sequence=sha(m/'finish/continuous.cpp'),
         registration=sha(o/'登记.json'),connectors=128,code=t[-2:],variant='C',model=sha(m/'model_provenance.json'),evaluator=sha(B/'finish/evaluate.py'))
    r=dict(tag=t,model=d['model'],current_input=sha(p/'input.json'),source_profile=sha(orig[3]/'input.json'))
    dest=D/v/'回放记录'/t
    if not (dest/'取证.json').is_file():extract(L,m,p,dest,False,d,r)
    result=read(dest/'取证.json');assert result['trial_manifest']==rec['manifest']
    paths0=names(dest)
    paths0.pop('校验清单.json',None)
    write(dest/'校验清单.json',paths0)
    write(o/'回放提取.json',dict(method=sha(Path(__file__)),receipt=result,record=sha(dest/'取证.json'),files=sha(dest/'校验清单.json')))
    print(t,'complete',result['raw_steps'],result['display_frames'])
if __name__=='__main__':assert __debug__;main(*sys.argv[1:])
