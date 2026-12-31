"""Publish offline navigation for the user's L install or the archive.
Only the user's local installation contains the original robot assets."""
from pathlib import Path
import argparse,sys,os,html,re,json
ad=Path(__file__).resolve().parents[3]
def portal(location,report=False):
    assert location in ('local','workspace','quick','full')
    local=location=='local'
    minimal=location=='quick'
    appendix=''
    ref={'local':'../装配接口/','workspace':'','quick':'装配接口/','full':'装配接口/'}[location]
    prefix=''if location in ('quick','full')else '../'
    if report:appendix=f'<a href="{ref}接触与装配核验.html">核验报告</a><a href="{ref}双模型核验.pdf">PDF ↗</a>'
    main='校正双环境/装配对照.html'if local else ref+'止推修正核验.html'
    replay='<a href="校正双环境/实手回放.html">实手回放 ↗</a>'if local else ''
    topic='本机版含 L 研究项目的三指手、机械臂和线束，按每个工况实际走到的阶段回放。'if local else '公开版提供模型、核验数据和判定。使用持有的 L 工程可在本机复建三指带线试验。'
    if minimal:topic='查阅版内含两款连接器的三维检视与整程记录。完整工程包另含 CAD 和本地复建程序。'
    variants=[
     ('J599-S3','J599 · A','无针插头，插座空孔','441','J599_pair'),
     ('J599-S3','J599 · B','无针插头，插座装 128 组金属插孔','953','J599_pair_socket_metal'),
     ('J599-S3','J599 · C','128 根针与 128 组金属插孔','1,081','J599_pair_full'),
     ('TE-D38999-J35-M3','TE · M3.1','128 对装齐，独立外壳和防松机构','1,082','M3_pair')]
    body=''
    for series,name,kind,n,key in variants:
        b=prefix+series+'/模型/'
        links=f'<td><a href="{b}CAD/{key}.FCStd">FreeCAD</a><a href="{b}CAD/{key}.step">STEP</a><a href="{b}交换/{key}.glb">GLB</a></td>'if not minimal else ''
        body+=f'<tr><td>{name}</td><td>{kind}</td><td>{n}</td>{links}</tr>\n'
    templates=Path(__file__).with_name('起始页.in').read_text()
    app=('<a href="J35-STEP.zip">四套 STEP ↧</a><a href="仿真模型/README.md">本机复建说明</a>'if local else '')
    extra=''if minimal else '<th>模型文件</th>'
    helptext='尺寸采用毫米。GLB 采用米。自由状态的模型将两端分开 18 mm，便于检查。'if not minimal else '实体数按各总装分别统计。两种无针状态分别保留。'
    text=templates
    for k,value in dict(topic=topic,ref=ref,prefix=prefix,replay=replay,main=main,app=app,appendix=appendix,variants=body,extra=extra,help=helptext).items():
        text=text.replace('@'+k+'@',value)
    assert not re.search('@[a-z]+@',text)
    if location in ('local','workspace') and (ad/'地面算法验证.html').exists():
        next_page='地面复握/装配对照.html'if local else '地面算法验证.html'
        actions=f'<a href="{next_page}">查看地面新控制 →</a>'
        retained=[]
        for run,k in [('静置','A_L01'),('提前','A_L05'),('联试','A_L09')]:
            folder=ad/'验证/换抓'/(run+'验证')/'地面'
            mark=folder/'离手保持'/(k+'.json')
            if not mark.is_file():continue
            receipt=json.loads(mark.read_text())
            base=json.loads((folder/'整程'/mark.name).read_text())
            assert receipt['evidence']==base['receipt']['trial_result']
            if receipt['observed'] and base['mechanical_observation']:
                label=k.replace('_L','')
                retained.append(label)
                if local:actions+=f'<a href="地面复握/{run}/实手回放.html?case={k}">{label} 实手回放 ↗</a>'
        label='、'.join(retained)
        note=f'<section class="banner" style="background:#163d4d;margin-bottom:12px"><div><small>地面新控制　/　仿真复核</small><h2>从带线抓取到撤手保持</h2><p>无针空座 {label} 各自从托盘起步，撤手后持续承载 60 秒。所用控制版本不同。原 L 要求 128 对针孔承载，无针版均保留 INCOMPLETE。J599 S3 的换向空程与样件不符。</p></div><nav>{actions}</nav></section>'
        text=text.replace('</header>','</header>'+note,1)
    return text
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('--local',type=Path);q.add_argument('--report',action='store_true');d=q.parse_args()
    (ad/'打开模型.html').write_text(portal('workspace',d.report))
    if d.local:(d.local/'打开模型.html').write_text(portal('local',d.report))
