"""Reconstruct the policy builds from the applied plant, without a trial,
recorded state or any controller result. Compare every tracked source."""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil,json,sys,re,hashlib,subprocess as sp
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent))
from 整程 import sha,read,setup
from 生成 import generate
from 提前承载 import make
def inspect_obj(x):
    # Do not alter either object. Accept only the host compiler's local
    # FILE label in the non-allocated ELF string table as a metadata delta.
    symbol=sp.check_output(['readelf','-sW',x],env={'LC_ALL':'C'}).decode()
    matches=[i.split()[-1]for i in symbol.splitlines()if ' FILE 'in i and ' LOCAL 'in i and 'tmpxft_'in i]
    assert len(matches)==1 and re.fullmatch(r'tmpxft_[0-9A-Fa-f]{8}_00000000-6_overlap\.cudafe1\.cpp',matches[0])
    names=sp.check_output(['readelf','-SW',x],env={'LC_ALL':'C'}).decode()
    line,=[s for s in names.splitlines()if ' .strtab 'in s and ' STRTAB 'in s]
    parts=line[line.index(']')+1:].split()
    assert parts[:2]==['.strtab','STRTAB'] and len(parts)==9
    offset,length=[int(v,16)for v in parts[3:5]]
    label=matches[0].encode();data=x.read_bytes()
    assert data.count(label)==1 and data[offset:offset+length].count(label)==1
    file_start=data.index(label)
    payload=sp.check_output(['cuobjdump','--dump-sass',x])
    assert b'compareFaces'in payload and b'sm_86'in payload
    return dict(object=sha(x),device=hashlib.sha256(payload).hexdigest(),label=matches[0],position=file_start,
                except_file_symbol=hashlib.sha256(data.replace(label,b'0'*len(label))).hexdigest())
def compare(left,right):
    official=read(left.parent/'build.json');independent=read(right.parent/'build.json')
    assert independent['baseline']==official['baseline']
    assert all(sha(left/k)==v for k,v in official['source'].items())
    assert all(sha(right/k)==v for k,v in independent['source'].items())
    assert set(official['source'])==set(independent['source'])
    changed=[k for k,v in official['source'].items()if independent['source'][k]!=v]
    assert set(changed)<={'finish/overlap.o'},changed
    a,b=[inspect_obj(folder/'finish/overlap.o')for folder in (left,right)]
    assert a['device']==b['device']and a['position']==b['position']and a['except_file_symbol']==b['except_file_symbol']
    return dict(objects=[a,b],verified_non_metadata=True,installed=sha(left.parent/'build.json'),regenerated=sha(right.parent/'build.json'),
        plant=official['baseline'],policy=sha(left/'finish/continuous.cpp'),monitor=sha(left/'control/load_guard.hpp'),
        count=len(official['source']),identical=len(official['source'])-len(changed),differences=changed,
        assessment=sha(left/'finish/evaluate.py'))
def run(L,z,out):
    assert shutil.disk_usage(z).free>311*2**30
    root=z/'新策略';e=root/'终检版';reports={}
    for v,code in [('A','05'),('C','01'),('TE','09')]:
        old=z/'构建'/v/'模型';doc=setup(L,old,v,code)
        with TemporaryDirectory(dir=e)as temp:
            p=Path(temp);a=p/'base/模型';a.parent.mkdir()
            generate(L,old,a)
            q=dict(base=compare(e/v/'模型',a))
            if v in ('A','C'):
                b=p/'cut/模型';b.parent.mkdir();make(a,b,True);q['early_short']=compare(e/'提前'/v/'模型',b)
            if v=='A':
                b=p/'full/模型';b.parent.mkdir();make(a,b,False);q['early_tray']=compare(root/'提前整程'/v/'模型',b)
            for k,x in q.items():
                print(v,k,x['count'],x['identical'],x['differences'],flush=True)
                assert x['assessment']==doc['evaluator']
            reports[v]=q
    report=dict(software={k:sha(here/k)for k in ['生成.py','提前承载.py','独立生成复核.py']},trials_launched=0,applied=reports)
    out.parent.mkdir(exist_ok=True,parents=True);out.write_text(json.dumps(report,indent=1,allow_nan=False,ensure_ascii=False)+'\n')
    assert all(a['verified_non_metadata']for v in reports.values()for a in v.values())
if __name__=='__main__':
    assert __debug__;run(*[Path(x).resolve()for x in sys.argv[1:4]])
