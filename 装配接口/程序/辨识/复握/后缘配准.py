"""Translate the registration by the measured model profile difference.
Same camera phase routine, approach, drive, force limits and verifier.
The seated-plane projection is only a screen. Actual contact is measured.
"""
import sys,json,shutil
from pathlib import Path
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent)]
from 整程 import read,sha
def make(baseline,result,screen):
    x=read(screen);ref=read(baseline.parent/'build.json')
    assert read(baseline/'model_provenance.json')['target']=='TE'
    assert x['reference']=='phase' and not x['control']
    target=26.6+((31.-20.0279)-(30.31-15.88))
    entry,=[a for a in x['candidates']if abs(a['operating_mm']-target)<1.e-8]
    assert entry['positive_translation']and entry['valid']==15
    assert not result.exists() and shutil.disk_usage(baseline).free>311*2**30
    for k,digest in ref['source'].items():assert sha(baseline/k)==digest,k
    shutil.copytree(baseline,result,ignore=shutil.ignore_patterns('bin','*.pyc','__pycache__'))
    p=result/'finish/continuous.cpp';s=p.read_text()
    assert s.count('26.6')==3 and s.count('mark.chosen!=26.6')==2
    p.write_text(s.replace('26.6',format(target,'.4f')))
    ref['source']['finish/continuous.cpp']=ref['changes']['finish/continuous.cpp']=sha(p)
    for k,h in ref['source'].items():assert sha(result/k)==h
    ref.update(reset_parent=sha(baseline.parent/'build.json'),target_mm=target,
         axial_change_mm=target-26.6,screen=sha(screen),profile_script=sha(Path(__file__)))
    (result.parent/'build.json').write_text(json.dumps(ref,ensure_ascii=False,indent=1)+'\n')
if __name__=='__main__':
    assert __debug__;make(*[Path(p).resolve()for p in sys.argv[1:4]])
