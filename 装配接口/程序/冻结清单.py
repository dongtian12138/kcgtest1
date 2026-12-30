"""Regenerate the independent version manifest from four completed model
builds and their recorded 2042_local launch inputs. Never rewrite on audit.
"""
from pathlib import Path
import json,zipfile,argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 版本核对 import BASE,stable,sha,read,compare
def freeze(builds,runs,out):
    cases={};data={};src=BASE/'复验/基线4输入.zip'
    assert sha(src)==read(BASE/'复验/输入来源.json')['digest']
    with zipfile.ZipFile(src)as z:
        for name in z.namelist():
            if not name.endswith('/input.json'):continue
            x=json.loads(z.read(name))
            tag=name.split('/')[-2];cases[tag]=stable({k:x[k]for k in ('scene','settings','sub')})
    assert len(cases)==8
    phase='平衡' if 'force_balance'in read(builds/'A/model_provenance.json')else '导向'
    refs=read(BASE/'验证'/phase/'独立环境/构建比对.json')
    for v in ('A','B','C','TE'):
        build=builds/v
        launch=read(runs/(v+'_2042_local')/'input.json')
        sub=stable({k:launch[k]for k in ('scene','settings','sub')})
        assert cases['2042_local']==sub
        h=sha(build/'model_provenance.json')
        assert h==refs[v]['provenance']
        manifest=launch['source']
        assert len(manifest)==99 and all(sha(build/k)==v0 for k,v0 in manifest.items())
        meta=read(build/'model_provenance.json')
        data[v]=dict(provenance=h,metal_pairs=meta['metal_pairs'],source=dict(sorted(manifest.items())))
    assert len({stable(x['source'])for x in data.values()})==4
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(dict(models=data,cases=cases),ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('builds','runs','out'):p.add_argument(arg,type=Path)
    a=p.parse_args();freeze(a.builds,a.runs,a.out)
