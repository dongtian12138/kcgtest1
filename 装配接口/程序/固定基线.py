"""Archive only the frozen B4 sources listed in sources.sha256 and 8 pairs of
input/outcome receipts. Compare against the published archive independently.
Generated logs, local interpreters, camera captures and per-step data stay out.
"""
from pathlib import Path,PurePosixPath
import zipfile,hashlib,sys,argparse,json,re,io
root=Path(__file__).resolve().parents[1]
def digest(b):return hashlib.sha256(b).hexdigest()
def safe(name,data):
    if not name or any(c in PurePosixPath(name).parts for c in ['..','.venv','.git','__pycache__','bin'])or name.startswith('/'):raise ValueError(name)
    if re.search(rb'(/(home|mnt|Users|tmp)/|file://|clipboard-|gh[pousr]_[A-Za-z0-9]{10,}|github[_]pat[_]|https?://[^ /\n:@]+:[^ /\n@]+@)',data):
        raise ValueError(name)
    if name.endswith('.npz'):
        with zipfile.ZipFile(io.BytesIO(data))as z:
            for n in z.namelist():safe(n,z.read(n))
def source_records(data):
    r={}
    for row in data.decode().splitlines():
        h,k=row.split('  ',1)
        if k in r or not re.fullmatch('[0-9a-f]{64}',h):raise ValueError(k)
        r[k]=h
    return r
def create(source,published):
    target=root/'复验';target.mkdir(exist_ok=True)
    out=target/'基线4输入.zip';temp=out.with_suffix('.part')
    recipe=source/'assembly'
    declared=(recipe/'sources.sha256').read_bytes()
    sel=source_records(declared)
    baseline=json.loads((root/'验证/静摩擦/八例/C/原始输入核查.json').read_text())
    unchanged=[];variants=[];records={}
    with zipfile.ZipFile(published)as old,zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        anchors=[k[:-len('sources.sha256')] for k in old.namelist()if k.endswith('assembly/sources.sha256')]
        assert len(anchors)==1
        def add(name,content):
            safe(name,content)
            o=zipfile.ZipInfo(name,(2026,12,30,0,0,0));o.external_attr=0o100644<<16
            z.writestr(o,content,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
            records[name]=digest(content)
        add('assembly/sources.sha256',declared)
        for name,hashval in sorted(sel.items()):
            f=recipe/name
            if f.is_symlink()or not f.resolve().is_relative_to(recipe.resolve()):raise ValueError(f)
            x=f.read_bytes()
            assert digest(x)==hashval
            previous=anchors[0]+name
            if previous in old.namelist()and old.read(previous)==x:unchanged.append(name)
            else:variants.append(name)
            add('assembly/'+name,x)
        assert set(variants)=={'finish/insert_load.hpp','finish/plant.hpp','finish/surface.hpp','finish/crossing.hpp'}
        assert len(unchanged)==131 and len(baseline)==8
        for item in baseline:
            for filename,hashval in [('input.json',item['input_sha256']),('result.json',item['M2_result_sha256'])]:
                rel='运行/'+item['case']+'/'+filename;b=(source/rel).read_bytes()
                assert digest(b)==hashval
                add(rel,b)
    with zipfile.ZipFile(temp)as z:
        assert set(z.namelist())==set(records)and len(records)==152
        for n,h in records.items():assert digest(z.read(n))==h
    temp.replace(out)
    provenance=dict(file=out.name,digest=digest(out.read_bytes()),official_release='https://github.com/dongtian12138/kcgtest1/releases/tag/assembly-baseline4-v1',
         published_zip_sha=digest(published.read_bytes()),original_match=len(unchanged),frozen_M2_changes=variants,entries=records)
    (target/'输入来源.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
    print(len(records),len(unchanged),variants,out.stat().st_size,provenance['digest'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('published',type=Path);q=p.parse_args()
    create(q.source,q.published)
