"""Create a separate, local viewer from the actually acquired trajectory.
The calibration, wrist adapter and 32-core flexible cable come from the
same L scene. No licensed mesh is stored in the public reports."""
from pathlib import Path
import sys,subprocess as sp,os,json,shutil
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent))
from 整程 import sha,read
def build(base,dest,old,ev):
    out=dest/'回放数据';src=base/'回放数据'
    out.mkdir(exist_ok=True,parents=True);ev.mkdir(exist_ok=True,parents=True)
    for k in ('腕部安装.json','腕部贴合.json'):
        if not (ev/k).exists():shutil.copyfile(old/k,ev/k)
        assert sha(ev/k)==sha(old/k)
    hp=base/'实手回放.html'
    h=hp.read_text().replace('三指装配回放 · J599 与 TE','地面复握与撤手 · 实际仿真轨迹').replace('L 差压复证','地面复握').replace('class="logo">L','class="logo">R')
    h=h.replace('三指载荷与装配回放','地面复握与撤手').replace('整程判定','原 L 整程判定')
    h=h.replace('<div id="compare"', '<div id="mechanics" style="font-size:13px;font-weight:600;line-height:1.6;margin:7px 0" aria-live="polite"></div><div id="compare"')
    h=h.replace('</body>','''<script src="回放数据/机械观察.js"></script><script>
function note(){const x=window.groundProof[document.body.dataset.loaded];document.getElementById('mechanics').textContent=x||''}
new MutationObserver(note).observe(document.body,{attributeFilter:['data-loaded']});note()
</script></body>''')
    labels={'提前':('提前换抓','_E'),'静置':('探测前复核','_S'),'投影':('试提投影','_P'),'定心':('合指前定位','_C'),'联试':('余隙复证','_G')}
    label,ending=labels.get(dest.name,('地面复握',''))
    if ending:
        h=h.replace('地面复握',label).replace('装配对照.html','../装配对照.html')
    assert '机械观察.js'in h
    (dest/'实手回放.html').write_text(h)
    for f in ['硬件.js','腕座.js','轨道.js','接头-A.js','接头-B.js','接头-C.js','接头-TE.js']:
        path=out/f
        if not path.exists():shutil.copyfile(src/f,path)
        assert sha(path)==sha(src/f)
    js=(src/'装配.js').read_text()
    assert 'L 差压复证'in js
    js=js.replace('L 差压复证',label)
    if ending:
        key='"装配对照.html?case="+i.id'
        assert js.count(key)==1
        js=js.replace(key,'"../装配对照.html?case="+i.id+"'+ending+'"')
    js=js.replace('撤手后复核未通过','INCOMPLETE · 原判未通过')
    (out/'装配.js').write_text(js)
def render(L,e,t,ev,show,tag):
    ad=here.parents[2];old=ad/'验证/L定版'
    build(t,show,old,ev)
    data=ev/'整程'/(tag+'.json')
    rec=read(data);assert rec['name']==tag and not rec['part_of_registered_L_score']
    root=e/'存证';m=e/rec['variant']/'模型';trial=e/'整程'/tag
    def run(name,*args):
        env={k:v for k,v in os.environ.items() if k not in ['PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE']and not k.startswith('J35_')}
        sp.run([sys.executable,'-Bu',here.parent/'回放'/name,*args],cwd=ad,env=env,check=True)
    run('导帧.py',L,e,root,ev,show,'--case',tag,'--index')
    run('出线复核.py',L,show,ev,root,'--case',tag)
    run('安装核对.py',show,ev,'--case',tag)
    run('腕座视野.py',m,trial,show,ev)
    run('腕座净空.py',m,trial,show,ev)
    notes={}
    for record in (ev/'整程').glob('*.json'):
        u=read(record)
        if not (ev/'显示回读'/record.name).exists():continue
        if u['mechanical_observation']:
            line='已核实撤离后持续机械承载。'
        else:line='未证实撤离后持续承载。'
        if u['pin_pairs']==0:line='无针机械试验。'+line+'原 L 评分要求 128 对承载。'
        if not u['native_ok']:line+='原生核验未通过。'
        notes[u['name']]=line
    (show/'回放数据/机械观察.js').write_text('window.groundProof='+json.dumps(notes,ensure_ascii=False)+';\n')
    print(tag,notes[tag])
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='assets':
        build(*[Path(p).resolve()for p in sys.argv[2:6]])
    else:render(*[Path(p).resolve()for p in sys.argv[1:6]],sys.argv[6])
