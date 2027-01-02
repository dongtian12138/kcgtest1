"""Separate completed native trajectories, late holds and pending starts."""
from 公用 import *
import contextlib,io
from 同版统计 import stats
from 可取证 import check
def page(versions):
    body=['# 满针装配的同版本对照','','每一行只列该版本和该种来料的独立整程。地面与轨道使用同一版本的控制程序。未运行的条件写作「未跑」，不能据此推断成败。只有原生装配、离手三秒复核和后续六十秒保持都通过时，才写作「60 秒通过」。已启动、仍在核验或只完成三秒检查的试验单列。求解中止和未通过原生验收的试验都列入已有结论的分母。未评分的诊断短段不列入本表。','','第一张表只统计前五种来料的原始测量条件。第二张表单列预留来料及增噪试验。可按工况查看[全部 L 记录](跨环境整程.csv)。','','|版本与登记|地面 60 秒通过 / 已有结论|微重力 60 秒通过 / 已有结论|同来料双环境通过 60 秒|待核验整程|','|---|---:|---:|---|---:|']
    details=[];additional=[]
    for v in versions:
        root=O/v
        with contextlib.redirect_stdout(io.StringIO()):stats(v)
        a=read(root/'同版整程.json');cfg=read(root/'定版.json')
        assert cfg['root']==a['identity']
        ex={x['t']:x for x in a['cases']};pending={x['t']for x in a['pending']}
        assert not set(ex)&pending
        table={q['label']:q for q in read(root/'配对条件.json')['matrix']}
        available=(root/'控制源码/源码校验.json').is_file()
        link_program=v+'/定版.json'
        heading='[冻结登记]('+link_program+')'
        if available:
            code=read(root/'控制源码/源码校验.json')
            assert code['root']==a['identity']and code['release']==sha(root/'定版.json')
            assert code['files']['finish/continuous.cpp']['raw']==cfg['assembly']['finish/continuous.cpp']
            assert code['files']['control/load_guard.hpp']['raw']==cfg['assembly']['control/load_guard.hpp']
            assert code['raw_zip']==sha(root/'控制源码/控制原文.zip')
            if (cfg.get('promoted')or {}).get('frame'):
                assert code['files']['finish/cable_view.py']['raw']==cfg['assembly']['finish/cable_view.py']
            link_program=v+'/控制源码/'
            heading='[控制源码](%s) · [原文件包](%s控制原文.zip)'%(link_program,link_program)
        else:
            assert not any(r['complete']for r in ex.values())
        details.extend(['',f'## {v}','',heading+f' · [逐指接触力和止口力]({v}/双环境记录.md)','',
            '|来料|地面|微重力|','|---|---|---|'])
        groups=[[],[]];complete=[];waiting=[0,0]
        for i in range(1,18,4):
            labels=['C_L%02d'%j for j in (i,i+2)]
            assert table[labels[0]]['supply']==table[labels[1]]['supply']
            subjects=[];name=table[labels[0]]['supply']
            for k,t in enumerate(labels):
                if t in pending:subjects.append('已启动，待核验');waiting[k]+=1;continue
                if t not in ex:subjects.append('未跑');continue
                r=ex[t]
                assert r['program']==a['identity'] and r['supply']==name and r['quality']=='原条件'
                assert r['scene']==('地面','轨道')[k]
                if r['short'] and r.get('hold')is None:waiting[k]+=1
                else:groups[k].append(int(r['complete']))
                if r.get('partial'):subjects.append('求解中止');continue
                with contextlib.redirect_stdout(io.StringIO()):out=check(v,t)
                assert out['short']==r['short']and out['approved']==r['complete']
                stamp='60 秒通过'if r['complete']else ('3 秒通过，60 秒待核验'if r['hold']is None else '3 秒通过，60 秒未过')if r['short']else '未过 '+r['original']
                link='保持60秒.json'if r['complete']else '整程.json'
                subjects.append(f'[{stamp}]({v}/记录/{t}/{link})')
            if all(t in ex and ex[t]['complete']for t in labels):complete.append(name.split('_')[0])
            details.append(f'| {name} | {subjects[0]} | {subjects[1]} |')
        values=[]
        for k,g in enumerate(groups):
            msg=('%d / %d'%(sum(g),len(g)))if g else ('待核验'if waiting[k]else '未跑')
            if waiting[k]:msg+='（%d 组待核验）'%waiting[k] if g else '（%d 组）'%waiting[k]
            values.append(msg)
        body.append(f"| [{v}]({link_program}) | {values[0]} | {values[1]} | {'、'.join(complete)or '无'} | {sum(waiting)} |")
        if (root/'统一实跑表.json').exists():
            from 统一实跑表 import cell,description
            registered=read(root/'统一实跑表.json')
            assert registered['code']==cfg['root']
            for ground,orbit,supply in registered['extras']:
                pair=[registered['runs'][key]for key in (ground,orbit)]
                if not any('enrolled'in r for r in pair):continue
                for k,r in enumerate(pair):
                    current=cell(v,r['t'],cfg)
                    assert current==r
                    if r['approved']:assert available
                    if 'enrolled'in r:
                        assert r['lab']==('地面','轨道')[k]and r['scenario'].split('_')[0]==supply
                tag=('复验供件' if (root/'补充核验方案.json').is_file() and read(root/'补充核验方案.json').get('previous')else '预留供件')if ground.startswith('C_H')else '测量扰动'
                links=[description(r).replace('](',']('+v+'/')for r in pair]
                additional.append(f"| [{v}]({v}/统一实跑表.md) | {supply} {tag} | {links[0]} | {links[1]} |")
    if additional:
        body+=['','## 追加工况','','1485 在 P76 冻结之后首次执行。之后同一供件已用于诊断，只能作为复验。测量扰动同时改变腕部载荷和相机误差。表内只列至少启动过一侧的供件。整程中曾触发保护、随后经复位通过的记录也保留保护次数，见各版本实跑表。','','|版本|来料和条件|地面|微重力|','|---|---|---|---|',*additional]
    body+=details+['','负载数据来自仿真。R5 手册列出的指尖操作力与多点接触合力需要分开核对，见[量程与扭矩说明](手册与仿真载荷.md)。']
    (O/'同版本对照.md').write_text('\n'.join(body)+'\n')
    print('\n'.join(body[8:8+len(versions)]))
if __name__=='__main__':assert __debug__;page(sys.argv[1:])
