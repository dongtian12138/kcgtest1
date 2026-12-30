"""Record the comparisons made between the research builds and a separate
Python environment restored from the release inputs. No simulator is started.
"""
import json,hashlib,shutil,argparse,sys
from pathlib import Path
base=Path(__file__).resolve().parents[1];V=base/'验证';D=V/'导向'
def digest(f):
    with f.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def read(f):return json.loads(f.read_text())
def compare(location,models,out):
    out.mkdir(exist_ok=True,parents=True);records={}
    for tag in ('A','B','C','TE'):
        source=location/(tag+'-geometry')
        work=source/'evidence';label=tag if tag=='TE'else'C'
        item=read(source/'receipt.json');original=models/tag
        assert item['model']==tag and item['action']=='geometry'
        assert item['input_archive']==digest(base/'复验/基线4输入.zip')
        assert digest(original/'model_provenance.json')==digest(source/'model/model_provenance.json')==item['provenance']
        model=read(original/'model_provenance.json')
        assert 'geometry_indices'in model and 'guide_envelope'in model and 'separation'in model
        related={x['output'] for x in model['diff'].values() if x['output']}
        for f,data in model['diff'].items():
            if data['output']:assert digest(original/f)==digest(source/'model'/f)==data['output'],f
        for f in (work/'几何').iterdir():shutil.copyfile(f,out/f.name)
        traces=sorted((work/'导程回读').glob('*.csv'))
        assert len(traces)==3
        for z in traces:assert digest(z)==digest(V/'跨界/导程回读'/z.name.replace(tag+'_',label+'_')),z
        assert digest(work/'牙端'/(tag+'.csv'))==digest(V/'跨界/牙端'/(label+'.csv'))
        X=V/'平衡'if 'force_balance'in model else D
        assert digest(work/'编号'/(tag+'.json'))==digest(X/'编号'/(tag+'.json'))
        if X!=D:
            assert model['force_balance']['base']==read(D/'独立环境/构建比对.json')[tag]['provenance']
            assert model['force_balance']['source']==digest(base/'模型/步末平衡.hpp')
            assert digest(source/'geometry_model/model_provenance.json')==model['force_balance']['base']
            pre=read(source/'geometry_model/model_provenance.json')
            assert [k for k,z in model['diff'].items() if pre['diff'][k]!=z]==['finish/plant.hpp']
            item.update(compared_equilibrium_only=True)
        for f in (work/'入口').iterdir():assert digest(f)==digest(D/'定姿'/f.name),f
        item.update(model_source_identical=True,different_from_original_files=len(related),three_mesh_work_matches=True,
         endpoint_table_matches=True,guide_compared=True,native_tables_compared=True)
        if tag in ('C','TE'):
            s=location/(tag+'-separation');r=read(s/'receipt.json')
            assert r['provenance']==item['provenance'] and r['complete']
            items=list((s/'evidence/局部分离').glob('*'))
            assert len(items)==8
            assert all(digest(i)==digest(V/'压力/最小分离'/i.name)for i in items)
            history=list((s/'evidence/起牙').glob('*'))
            assert len(history)==2 and all(digest(i)==digest(X/'起牙'/i.name)for i in history)
            assert r['restart_samples']>0 and r['restart_worst']<1.e-9
            item.update(regression=r)
        records[tag]=item
    assert all(s.get('compared_equilibrium_only',False)==(out.parent.name=='平衡')for s in records.values())
    (out/'构建比对.json').write_text(json.dumps(records,indent=2)+'\n')
    print('four model digests. All compiled geometric tables, mesh and finite-work tests matched.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('restored',type=Path)
    p.add_argument('models',type=Path);p.add_argument('--out',type=Path,default=D/'独立环境')
    a=p.parse_args();compare(a.restored,a.models,a.out)
