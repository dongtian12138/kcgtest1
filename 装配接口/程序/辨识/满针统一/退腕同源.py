"""Replay comparisons from saved post-turn checkpoints only. Never
transfer a success to an earlier failed run. Test the physical and ctrl
prefixes, sensor clock and below-limit transfer separately."""
from 候选握持 import *
from 步间界限 import pilot
from 临界复算 import sources
from 起点与独立整程 import diff
def previous():
    for v,k in roster():
        _,label,control,title=k.split('/')
        t=title[:5];end=int(title.split('_')[-1])
        yield v,k,'同抓/'+label+'+'+control+'/rebound_lift/'+t+'_'+str(end-4)+'_'+str(end)
def test(v,prior,seq):
    p1=O/v/(prior+'.json');p2=O/v/(seq+'.json')
    if not p2.is_file():return
    first=read(p1);q=read(p2)
    base=D/v/prior/'记录';new=D/v/seq/'记录'
    e=q['entry'];j=e['start']-1;t=e['case']
    assert e['candidate']=='rebound_lift' and e['locked']==sha(base.parent/'登记.json')
    assert e['last']==j+5 and not first['scored']and not q['scored']
    assert not read(new/'run.json')['warnings']
    for ext in ('','.ctrl'):
        f=f'trace.csv.rest_{j+1}'+ext
        assert e['signals']['finish/'+f.replace('trace.csv.rest','trajectory.csv.at')]==sha(base/f)
    result=case(v,seq,'P66')
    assert result['exact_setup'] and not result['turns']
    # Both branches must enter the same pressure handoff at the same
    # physical tick, regardless of how long they take to drain afterwards.
    def trigger(d):
        row=next(z for z in lines(d/'trace.csv.transfer_state') if int(z['index'])==j+3)
        assert int(row['hit'])>0
        return row
    old=trigger(base);trial=trigger(new)
    for key in ('hit','drop_N','light_N','light_Nm','minB_Nm','evidence'):
        assert old[key]==trial[key]
    tag=int(old['hit'])
    g=get(v,new/'trace.csv.guard',78)
    count=tag-int(g[0,0])+round(g[0,3]*7680.)-1
    assert count>0
    matches={}
    for f,width,stride in sources:
        a=get(v,base/f,width);b=get(v,new/f,width)
        k=e['at'] if stride==1 else int(np.searchsorted(a[:,0],b[0,0]))
        w=diff(a[k:k+len(b)],b)
        matches[f]=dict(matching_rows=w,prior_offset=k,samples_per_row=stride)
        assert w>=count//stride-1,(v,t,f,w,count)
    bound=pilot(v,t,seq,j+2)
    result.update(activated=j+1,matching_prefixes=matches,common_through_before_release=count,
       prior_digest=sha(p1),raw_check=trial,prior_transfer=old,sweep=bound,local_clean=bool(
       result['local_clean'] and bound['within_sample_box_clear']and int(trial['new_ready'])))
    file=O/v/'分段余量'/('-'.join(seq.split('/'))+'.json')
    if not file.is_file():
        sp.run([sys.executable,'-Bu','短段净空.py',v,t,seq],check=True)
    geometry=read(file)
    assert geometry['trace']==sha(p2) and geometry['reader']==sha(HERE/'短段净空.py')
    result.update(distal_evidence=sha(file),distal_lower_mm=geometry['lower_mm'],
            distal_budget_ok=geometry['eligible_distal_screen'])
    return result
def report():
    cases=[z for z in (test(*a)for a in previous())if z]
    out=O/'P66';assert spec('P66')['mode']=='rebound_lift'
    write(out/'卸力断点.json',dict(formal=False,script=sha(Path(__file__)),selection=sha(HERE/'候选握持.py'),
       controller=registered('P66'),results=cases))
    page=['# 从已旋到末抓的同一断点复查卸载','',
      '每一行都从该次正旋结束时保存的物理状态和控制历史开始。原动作和新动作从同一文件读取，复核六路记录至少一致到卸力触发前。表中力峰仅覆盖正旋之后的短段。这些试验不替代托盘起步，也不把前一抓或上次独立试验的成绩拼入本次。','',
      '| 来料与环境编号 | 起始动作 | 卸力前同状态步数 | 原卸力核验 | 新卸力核验 | 三指对插头合力峰 N | 卸力窗口最小间距 mm | 3 秒最低止口 N | 卸力及保持 | 原预算下末节余量 mm | 追加筛查 |',
      '|---|---:|---:|---|---|---|---:|---:|---|---:|---|']
    for z in cases:
        stamp=lambda x:'通过' if int(x['new_ready'])else'未通过'
        f='../'+z['v']+'/'+z['source']+'.json'
        low=min(v for a in z['geometry']for v in a['min_mm'])
        page.append('| '+' | '.join([f"[{z['t']}]({f})",str(z['activated']),f"{z['common_through_before_release']:,}",
          stamp(z['prior_transfer']),stamp(z['raw_check']),' / '.join(f'{x:.2f}' for x in z['peak_N']),
          f'{low:.4f}' if low<1 else '≥ 1.00',f"{z['physical']['seat_min_N']:.2f}" if z['physical'] else '—',
          '通过'if z['local_clean']else'未通过'])+' |')
    page+=['',f"卸力及保持通过 {sum(q['local_clean']for q in cases)} / {len(cases)}。加入原分组误差预算后的末节筛查通过 {sum(q['local_clean'] and q['distal_budget_ok']for q in cases)} / {len(cases)}。两列分开保留。后者也只检查短段，不替代整程评分。",'',
     '追加筛查采用整程的 CAD 末节表面、分组算法及 0.32 mm 位移预算。余量为负表示这个预算下没有正下界，不能据此认定实物发生穿透。见[1867 的完整复查](../P65/1867净空复核.md)。','',
     '法兰检查以卸力触发前 100 ms 至后 600 ms 的实际姿态为准。步间另按各关节角在相邻样本端点之间的条件，给出点位移上界。间距大于 1 mm 时只报告下界。原始碰撞记录覆盖整条短段。','',
     '[逐条测功、线束、间距及时间数据](卸力断点.json) · [P65 的未预热与预热对照](../P65/开发短段.md)']
    (out/'卸力断点.md').write_text('\n'.join(page)+'\n')
if __name__=='__main__':assert __debug__;report()
