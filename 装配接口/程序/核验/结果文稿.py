"""Render the comparison directly from the verdicts. Never run on an incomplete set."""
from pathlib import Path
from collections import Counter
from 构建 import V,root,group,csvrows,read
def table(labels,rows):
    head=['| '+' | '.join(labels)+' |','|---|'+'---:|'*(len(labels)-1)]
    return '\n'.join(head+['| '+' | '.join(str(k)for k in row)+' |' for row in rows])
codes={'SEATED_AND_LOADED':'保持通过','SEATED_THEN_RELAXED':'抵实后卸载','INCOMPLETE':'未完成',
       'STOP_KEY':'寻键中止','STOP_ROTATION':'旋拧中止','STOP_TRANSFER':'交接中止'}
def fmt(x):return '—'if x is None else f'{x:.4f}'
def main():
    vals=group('静摩擦')
    assert len(vals)==8
    folder=V/'静摩擦/八例'
    s=read(folder/'汇总.json')
    cases=[];aggregate=[]
    for key,name in [('old','TE M2 原始档案'),('C','J599 C 满针'),('TE','TE M3.1 满针')]:
        outcomes=Counter(z[key]if key=='old'else z[key]['status'] for z in vals)
        assert outcomes== (s['M2_original']if key=='old'else s[key]['original_outcomes'])
        assert set(outcomes)<=set(codes)
        aggregate.append([name,outcomes['SEATED_AND_LOADED'],outcomes['SEATED_THEN_RELAXED'],outcomes['INCOMPLETE'],outcomes['STOP_KEY'],outcomes['STOP_ROTATION']])
        assert sum(aggregate[-1][1:])==8
    def bound(z,k):
        return fmt(z['gap'])if z['hold']is not None else codes[z['status']]
    for z in vals:
        key=z['id'];i,mode,*_=key.split('_');nick=i+' '+{'local':'局部','uniform':'全周','edge':'边缘'}[mode]+('预设'if i=='1867'else'')
        row=[nick,codes[z['old']]]
        for k in ['C','TE']:
            v=z[k]
            row.extend([f"[{bound(v,k)}](验证/静摩擦/八例/{k}/{key}/原判.json)",f"{max(v['N']):.2f}"])
        cases.append(row)
    total=sum(s[k]['all_steps']for k in ('C','TE'))
    alerts=sum(s[k]['solver_warning_mentions'] for k in ('C','TE'))
    outside=sum(s[k]['out_of_table']for k in ('C','TE'))
    held=[z[k]for z in vals for k in ('C','TE')if z[k]['hold']is not None]
    n=len(held)
    def span(key,field):
        x=[z[key][field]for z in vals if z[key]['hold']is not None]
        return f'{min(x):.3f}–{max(x):.3f}'
    flags=[z for z in held if z['reason']=='seat_reaction_seen']
    peakrows=[]
    for row in csvrows(folder/'峰值接触.csv'):
        if row['model']=='TE' and float(row['max_abs_tangential'])>.95:peakrows.append(row)
    text=f"""# 默认装配接口的八组复跑

[交互核验](接触与装配核验.html)　[四页报告](双模型核验.pdf)　[逐例记录](验证/静摩擦/八例/新旧对照.csv)　[三指力峰](验证/静摩擦/八例/三指原始峰值.csv)　[完整汇总](验证/静摩擦/八例/汇总.json)

基线 4 的判定是旋紧后松开、撤手，并在之后的 3 秒内维持金属止口承载。沿用原程序的结果，未到末段的运行保留中止原因。

{table(['接触模型','保持通过','抵实后卸载','已撤手未通过','寻键中止','旋拧中止'],aggregate)}

旧 M2 一行取自原始档案。另两行来自带切向弹性记忆的当前接口，每个型号都装齐 128 对机械接触件。八个来料是固定的验证样例。不能据此估计实际生产良率，或把更换多个物理量后的差异全部归因于防松机构。

## 逐例对照

差值为撤手后的本体深度距金属止口还有多少，单位 mm。正值表示仍有间隙。没有保持记录时列出原始中止类别。“峰”是三根手指中最高的单指法向力标量和，单位 N，所有接触点先按同一积分步合计。点击单元格可看三指分别的法向力峰和合力峰。

{table(['来料','旧 TE M2','J599 差 mm','J599 峰 N','新 TE 差 mm','TE 峰 N'],cases)}

两款共记录 {total:,} 个动力学积分步。各自原始运行日志的告警计数合计 {alerts}，力表越界计数合计 {outside}。这些计数无法排除所有步长误差。

## 交接与保持

- {n} 次有保持窗，其中 {sum(bool(x['withdrawn'])for x in held)} 次撤手，{sum(x['pairs']==128 for x in held)} 次全窗最少 128 对有载，{sum(x['cover']>=0 for x in held)} 次全窗已遮红带，{sum(x['hold']==0 for x in held)} 次止口最小反力为零。只缺金属止口受力条件的有 {len(flags)} 次。
- 有保持窗的 J599 交接深度为 {span('C','hand')} mm，TE 为 {span('TE','hand')} mm。交接由接触反力触发，6 mm 仍为途经节点，7.85 mm 仍为名义交接位置。
- J599 撤手距止口 {span('C','gap')} mm，TE 为 {span('TE','gap')} mm。原 M2 在 14.605 mm 处施加刚性止挡反力。修订后的 14.605 mm 为周边密封初触，15.0114 mm 为金属台肩名义位置。还同步复核了工作螺纹、抓持表面和端子，详见[原装配模型核查](../TE-D38999-J35-M3/README.md)。
- 其余 {16-n} 次没有合格的保持窗。[中止复核](中止复核.md)将控制器输入逐拍重放和事后实况对照，区分重复受阻、试插被挡和旋拧动作预算耗尽。
- [TE 的峰值姿态](验证/静摩擦/八例/峰值接触.csv)中，有 {len(peakrows)} 次已撤手工况在极值时刻存在周向分量超过 0.95 的接触法线。单触点峰值、法向力标量和与三维合力的含义不同。见[力峰与步长](步长与力峰.md)。

## 哪些东西保持不变

[八组输入比对](验证/静摩擦/八例/C/原始输入核查.json)分别核对场景、原配置以及 15 个运动、分支和评分源文件。取件搬运、寻键采用 1,920 Hz，交接及以后的动力学采用 7,680 Hz。全部从托盘独立开始。2042 局部只计一次。[同来料回放](三指地面回放.html)中的无针、软胶和 L 方案均不并入上表。中断重跑按完整那一次计，不把重复片段当成新样本。

[首轮记录](八例结果.md)保留单侧齿面求解的差异。[双侧齿谷对照](验证/双面/八例/汇总.json)沿用了同一批 TE 记录，只重算 J599。[静置和两向起动](齿谷验证.md)说明了为什么默认改用带切向变形的物理接口。没有改控制策略去追求更高通过率。
"""
    (root/'八组复跑.md').write_text(text)
if __name__=='__main__':main()
