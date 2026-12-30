"""Keep the original registered L laboratory, 400-km environment, arm,
33-node harness, 26 channels, playback, controls and stage timeline.
Remap the assembly and case selector to newly verified trajectories.
"""
from pathlib import Path
import os,sys,re,json,shutil,tempfile,subprocess as sp,argparse
from 硬件 import read,sha
here=Path(__file__).resolve().parent
def once(s,a,b):
    assert s.count(a)==1,(a,s.count(a))
    return s.replace(a,b)
def between(s,a,b,value):
    i=s.index(a);j=s.index(b,i+len(a))
    return s[:i]+value+s[j:]
def build(L,out,assets,stamp):
    src=L/'场景';to=out/'回放数据';to.mkdir(parents=True,exist_ok=True)
    if not assets:assets=L.parent/'D衍生_接触纠偏与保持_M2八例/核验/可视环境/node_modules'
    launcher=assets/'@esbuild/linux-x64/bin/esbuild'
    assert launcher.is_file()
    scene=(src/'装配主体.js').read_text()
    ui=(src/'操作.js').read_text()
    html=(src/'实手回放.html').read_text()
    scene=between(scene,'  if(j==24){',' cameraAnchor=',' }\n')
    scene=between(scene,'   }else if(j==21)paint=', '   m.customProgramCacheKey=', '   }\n')
    scene=once(scene,'if(j>=21){m.clippingPlanes=[clip];m.side=T.DoubleSide;m.clipShadows=true}','')
    scene=once(scene,' || j==21 || j==24','')
    scene=once(scene,'rig(await inflate(D.geom));bench();rod=harness()', 'rig(await inflate(D.geom));await connector();bench();rod=harness()')
    scene=once(scene,'-31.0134','-partConfig.lead_depth')
    scene=once(scene,'-31.025','-partConfig.lead_depth-.0116')
    scene=between(scene,'  if(j>=21)o.children[0]', ' }\n draw()\n}\nfunction findTime','  if(j>=21)sectionMode(o,kind)\n')
    # Remove alternate-controller choices. Current selections are bound to
    # the type of connector, input precision and physical environment.
    ui=between(ui,'function choose(){','let interval,',(here/'选择.js').read_text())
    ui=between(ui," const latest=!!row.latest"," await script(tag)"," const tag=row.id\n")
    ui=once(ui,"if(A.id!==tag||A.groups.length!==26||A.cores!==32)","if(A.id!==tag||A.variant!==partConfig.variant||A.groups.length!==26||A.cores!==32)")
    ui=between(ui," $('refs').href="," $('compare').textContent="," $('refs').href='装配对照.html?case='+row.id\n")
    ui=between(ui," $('baseline').textContent="," $('alarm').disabled=",""" $('baseline').textContent='100 毫秒最高 '+fmt(Math.max(...A.full['窗口峰100msN']),2)+' N　手线重叠 '+A.handwire+' 帧'
 if(A.reason)$('info').textContent=reason(A.reason)+' · '+A.reason
""")
    ui=between(ui,' if(row.ref&&!window.K_PORTABLE){'," $('fix').textContent=",'')
    ui=between(ui," $('seal').textContent="," $('settings').textContent="," $('seal').textContent='记录 SHA-256　'+A.evidence\n")
    ui=once(ui,"' N　后段全桥 1 kHz　积分 7680 Hz　显示 '","' N　前段 1,920 Hz'+(A.join==null?'':'　后段 7,680 Hz · 全桥 1 kHz')+'　显示 '")
    ui=once(ui,"if(A.reason)$('info').textContent=reason(A.reason)+' · '+A.reason","if(A.reason)$('info').textContent=reason(A.reason)+' · '+A.reason\n if(A.variant==='A'||A.variant==='B')$('info').textContent+='\u3000无针机械对照，32 芯为等效随动负载。'")
    ui=between(ui," $('sceneInfo').textContent="," $('cursor').max=",""" $('sceneInfo').textContent=partConfig.label+' · '+(orbital?'400 km 轨道随行工位':'地面实验室')+' · '+label(A.key)
 document.body.dataset.orbit=String(orbital)
""")
    ui=between(ui,' const mark=((another',' let at=mark?',""" const mark=spins.at(0)||A.stages.find(x=>x.阶段==='寻键推进')||A.stages.find(x=>x.阶段==='试提')
""")
    ui=between(ui,' const url=new URL(location.href);url.search='," document.body.dataset.loaded=", """ const url=new URL(location.href);url.search=new URLSearchParams({case:row.id})
 try{history.replaceState(null,'',url)}catch{}
 document.title=partConfig.label+' · '+label(row.key)+' · L 差压复证'
 document.body.dataset.series='identified'
""")
    ui=once(ui,"const human=k=>", """const reason=x=>({'guard released':'保护已触发，程序未批准继续撤手',ARC_END:'搜索达到原角程边界',LIFT_A_BACK:'试提前端面深度分布未通过检查',LIFT_B_BACK:'试提后端面深度分布未通过检查',TIME:'达到原时间边界',DRIFT:'试提前后位移未通过检查'}[x]||'原程序记录的停止原因')
const human=k=>""")
    # Declarations for connector() precede launch and are shared by both modules.
    js=between(scene,'function rig(geo){',' const p=Array.from({length:25}',(here/'装配件.js').read_text()+'\nfunction rig(geo){\n')+ui
    assert not any(k in js for k in ('31.0134','-13.01','row.latest','row.prior','row.ref','latest?','another?'))
    html=once(html,'实手装配回放 · L / TE D38999','三指装配回放 · J599 与 TE')
    html=once(html,'<small>TE D38999 J35 · M2 · 动力学仿真</small>','<small id="variant">L 差压复证 · 实手三维记录</small>')
    html=between(html,'<select id="series"','<select id="lab"','<select id="series" aria-label="连接器"></select>')
    html=html.replace('独立复验轨迹显示 12 Hz 交替帧，','').replace('J 回放的指号顺序与此相反。','')
    html=html.replace('地球视角是示意。','地球视角是示意。连接器使用对应 CAD 外形。传感器和场景外观用于定位。导线从各孔引出，汇束后沿求解的 33 个节点显示。')
    html=once(html,'</style>','''#variant{color:#326458;font-weight:600}#series{color:#11584c;font-weight:650}
@media(max-width:1070px){header{flex-wrap:wrap}.tools select{max-width:152px;padding-inline:6px}}
@media(max-width:630px){.tools{display:grid;grid-template-columns:1fr 1fr;width:100%}.tools select{width:100%;max-width:none}#variant{font-size:11px}.note{pointer-events:none}}
</style>''')
    with tempfile.TemporaryDirectory()as tmp:
        entry=Path(tmp)/'画面.js';entry.write_text(js)
        sp.run([str(launcher),entry,'--bundle','--minify','--legal-comments=none','--charset=utf8','--outfile='+str(to/'装配.js')],check=True,env={**os.environ,'NODE_PATH':str(assets)})
    (out/'实手回放.html').write_text(html)
    keys=['实手回放.html','装配主体.js','操作.js','紧凑.py','导出.py']
    record=dict(original={k:sha(src/k)for k in keys},output_html=sha(out/'实手回放.html'),js=sha(to/'装配.js'),bridge={f.name:sha(f)for f in here.iterdir()if f.suffix in ('.js','.py')},
         three=read(assets/'three/package.json')['version'],display_fps=24,segments=32)
    if stamp:stamp.write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
    print(record['three'],record['output_html'][:16])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('project',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--assets',type=Path);p.add_argument('--stamp',type=Path)
    a=p.parse_args();build(a.project.resolve(),a.out.resolve(),a.assets,a.stamp)
