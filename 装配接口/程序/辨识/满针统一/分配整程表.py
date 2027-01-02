"""Summarize the static minimax and signal direction audit.
External holdout and perturbation records are not used for selection."""
from 进度 import *
def report(v):
    home=O/v;matrix=read(home/'统一实跑表.json');ids=matrix['main']
    assert len(ids)==10 and matrix['primary_passed']==10
    pairs=[]
    for t in ids:
        a=home/'分配边界'/(t+'.json');b=home/'轴向分担'/(t+'.json')
        x=read(a);y=read(b)
        assert sha(a)==y['source']and sha(home/'记录'/t/'整程.json')==x['trial']
        assert x['review']==sha(HERE/'三指分配边界.py')and y['reader']==sha(HERE/'轴向分担回读.py')
        assert x['clean_packets']==y['total']and x['peak']['includes_true_peak']
        assert not (x['scored']or y['scored']or x['control_changed'])
        assert x['t']==t==y['t']and x['fixed_resultant_rank_three']==y['total']
        pairs.append((x,y))
    allh=sum(a['high_packets']for a,b in pairs);n=sum(a['clean_packets']for a,b in pairs)
    loss=sum(a['sensor_worse']for a,b in pairs)
    opp=sum(b['heaviest_opposes_another']for a,b in pairs)
    most=sum(b['heaviest_is_pushing_most']for a,b in pairs)
    pos=[sum(b['series'][k]['pos']for a,b in pairs)for k in range(4)]
    check=sum(a['reconstructed_lp_count']for a,b in pairs)
    discrepancy=max(a['lp_error_N']for a,b in pairs)
    rows=['# 只改变三指握力能降低多少峰值','',
     '对冻结的 '+v+' 原始十次实跑做静态复算。每个 240 Hz 传感间隔最多取一个时刻，选三指中合力模长最大的一步。只看交接后记录。以 30 N 为观察线，共有 '+str(allh)+' 个超过观察线的时窗。去掉手指未全部承载、同时接触其他零件的时刻，保留 '+str(n)+' 个三指仅接触螺套的时窗。这里每个时间窗只计一次，[传感时差表](载荷整程表.md)按手指与时间窗的组合统计。','',
     '## 给定接触方向时的分配余量','',
     '在每个时刻，把同一指所有接触力同时乘一个非负倍数，三个倍数可不同。保持三指合计轴力与绕螺套轴的力矩。将每指合力乘以各自倍数，令三者最大值最小。这个试算允许横向合力和弯矩变化，也没有加入驱动饱和与刚度限制。结果只描述这一种冻结方向的假设，真实控制器未使用下表中的接触力。','',
     '两条等式约束给出一条直线，在非负区间边界和三条一次函数交点中找最小值。另对每次峰值最高的 8 个时窗独立运行线性规划，合计 '+str(check)+' 个时窗，最大目标偏差 '+format(discrepancy,'.2g')+' N。全部 '+str(n)+' 个时窗中，若再固定横向合力，三个向量列都达到满列秩，单靠这种同比缩放不能同时保持原负载并降低峰值。','',
     '|来料和场景|原峰 N|两项约束下最低峰 N|此时横向合力变化 N|轴向受力极差 N|受力最大指|前一个包估计方向一致的时窗|',
     '|---|---:|---:|---:|---:|---:|---:|']
    for a,b in pairs:
        t=a['t'];item=matrix['runs'][t];m=a['peak'];t0=item['scenario'].split('_')[0]+' '+item['lab']
        rows.append(f"|[{t0}](分配边界/{t}.json)|{max(m['original_N']):.3f}|{m['best']['maximum_N']:.3f}|{m['best']['resultant_change_N']:.3f}|{b['span_N']:.2f}|F{b['peak_finger']}|[{b['series'][0]['pos']} / {b['total']}](轴向分担/{t}.json)|")
    rows+=['',f"上表每行取该次整程的最高单指合力时刻。若用前一包的估计量计算倍数，再直接乘到接下来峰值时刻的实际各指力上，有 {loss} 个时窗会升高峰值。这样做还可能改变实际轴力和传矩。它是估计偏差试算，不能当作闭环控制结果。",'',
       '## 为什么考虑腕部姿态','',
       f"对 {n} 个时窗，最大合力指在 {most} 个时窗中同时承受最大的正向轴向反力，在 {opp} 个时窗中该指承受正向轴向反力、另有至少一指承受反向轴向反力。这个方向按插头对手指的反力表示。公共轴向力不能体现指间载荷差。",'',
       '从三指各自的轴向估计中减掉均值，实测合力的轴向分量也这样处理。二者点积为正，算方向一致。离峰值最近的已送达传感包以及再提前 2、11、24 包时，方向一致的时窗数分别为 '+'、'.join(map(str,pos))+'。这里记录的是时窗数，连续峰值可能跨越多个时窗。估计有时也会指向相反方向。','',
       '这个观察支持把腕部绕抓持面的微小转动作为一个独立对照。是否降低峰值、是否仍能传矩和安全撤手，都必须看实际闭环。','',
       '[静态分配程序](../../../程序/辨识/满针统一/三指分配边界.py) · [轴向信号复核](../../../程序/辨识/满针统一/轴向分担回读.py) · [原始十次](统一实跑表.md)','']
    (home/'三指分担余量.md').write_text('\n'.join(rows))
    print(allh,n,loss,opp,most,pos,check,discrepancy)
if __name__=='__main__':assert __debug__;report(sys.argv[1])
