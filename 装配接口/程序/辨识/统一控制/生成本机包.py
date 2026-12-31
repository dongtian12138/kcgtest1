"""Local archive only. The source tree here intentionally excludes private
simulation assets. The export is created outside the Git work paths."""
from pathlib import Path
import zipfile,hashlib,sys,json,os,shutil
from 比对实参 import root,report,sha,read,canonical
here=Path(__file__).resolve().parent
def build(U,v):
    g=U/v;m=g/'新策略/联试整程/A/模型';out=root.parent/'交付件/同版地面'
    d=read(report/v/'统一登记.json');s=read(m.parent/'build.json')['source'];a=read(m/'model_provenance.json')
    assert canonical(s)==d['candidate']['source'] and all(sha(m/k)==h for k,h in s.items())
    intro=here/'本机说明.md'
    assets={'统一仿真.py':here/'统一仿真.py','共用控制.toml':g/'输入/控制.toml','腕座.js':root.parent/'交付件/校正双环境/回放数据/腕座.js','使用说明.md':intro}
    jobs={}
    for x in d['cases']:
        jobs[x['tag']]=dict(id=x['scene']['id'],supply=x['scene']['mode'].split('_')[1],
           task={k:x['task'][k] for k in d['external_fields']},toml=x['toml'],extra=x['extra'])
    def encoded(o):return (json.dumps(o,ensure_ascii=False,indent=1)+'\n').encode()
    work=encoded(jobs);h={k:sha(p) for k,p in assets.items()};h['任务.json']=hashlib.sha256(work).hexdigest()
    seal=encoded(dict(version=v,connector=a['version'],assets=h,sources=s,model_build=canonical(s),
         compiled=d['candidate']['native'],common_toml=d['common_toml'],settings=d['expanded'],actions=d['actions'],
         registration=sha(report/v/'统一登记.json')))
    name='J599-'+v+'-地面统一控制';file=out/(name+'.zip');tmp=file.with_suffix('.part')
    out.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5)as z:
        for k,p in assets.items():z.write(p,name+'/'+k)
        for k in sorted(s):z.write(m/k,name+'/模型/'+k)
        z.writestr(name+'/任务.json',work);z.writestr(name+'/控制清单.json',seal)
    with zipfile.ZipFile(tmp)as z:
        assert z.testzip()is None
        assert all(hashlib.sha256(z.read(name+'/模型/'+k)).hexdigest()==h for k,h in s.items())
        assert len(z.namelist())==len(h)+len(s)+1
    tmp.replace(file);file.with_suffix('.sha256').write_text(sha(file)+'  '+file.name+'\n')
    print(file.name,file.stat().st_size,sha(file))
if __name__=='__main__':assert __debug__;build(Path(sys.argv[1]),sys.argv[2])
