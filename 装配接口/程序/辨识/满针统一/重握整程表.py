"""Read the retests, including all stops. Eligibility is decided only
by the ordinary native criteria plus post-withdrawal load validation."""
from 进度 import *
from 可取证 import check
from 控制身份 import registered
def gather(v):
    folder=O/v;cfg=spec(v)
    assert cfg['mode']=='survey_transfer'
    controls=folder/'控制源码/源码校验.json'
    assert controls.is_file()and read(controls)['root']==cfg['root']
    snapshot=read(folder/'统一实跑表.json')
    assert snapshot['code']==cfg['root']
    out=[f'# {v} 的保护复位与满针装配','',
         '本版用同一控制器复验 1485。它在 P76 两种环境都触发了保护，之后用于分析。下表中的两次输入属于已知困难条件的复验。每次独立从托盘起步，控制程序不读旧轨迹。','',
          '[实跑控制源码](控制源码/) · [原文压缩包](控制源码/控制原文.zip) · [算法](统一控制说明.md) · [实际启动情况](统一实跑表.md) · [P76 的原始故障](../P76/预留供件重握.md)','',
          '|环境|从托盘起步的结论|单指瞬时峰 F1 / F2 / F3，N|100 ms 最高值 N|保护次数|离手 60 秒最低止口力 N|',
          '|---|---|---|---:|---:|---:|']
    details=[];cases={}
    for t in ('C_H01','C_H03'):
        p,g,o=paths(v,t)
        z=snapshot['runs'][t];name='地面' if t=='C_H01' else '微重力'
        if not z.get('sampled'):
            out.append(f"|{name}|{z['status']}|—|—|—|—|")
            continue
        proof=check(v,t);doc=read(o/'整程.json')
        assert z['approved']==proof['approved'] and proof['execution']==cfg['root']
        assert doc['registered']==sha(o/'登记.json')and z['record']==sha(o/'整程.json')
        times=lines(p/'finish/trajectory.csv.events')
        actual=[int(a['index'])for a in times if int(a['event'])>0]
        reset=[int(a['index']) for a in times if int(a['event'])<0]
        assert len(actual)==doc['alarms']
        peak=' / '.join(f'{x:.2f}' for x in doc['peak'])
        low='—';ref='整程.json'
        if z['approved']:
            ref='保持60秒.json';a=read(o/ref)
            assert a['observed']and a['matched']==77184 and a['summary']['total']==460800
            assert a['summary']['bad_steps']==a['summary']['touching_steps']==0 and a['summary']['pair_min']==128
            low=f"{a['summary']['low_stop_N']:.2f}"
        out.append(f"|{name}|[{z['status']}](记录/{t}/{ref})|{peak}|{max(doc['peak100']):.2f}|{len(actual)}|{low}|")
        data=dict(v=v,t=t,trial=sha(o/'整程.json'),signals=sha(p/'finish/trajectory.csv.events'),
                decision=sha(p/'finish/trajectory.csv.qualification'),approved=z['approved'],status=z['status'],
                evidence=sha(o/ref),actual=actual,resets=reset)
        cases[t]=data
        if not z['approved']:continue
        row,=[a for a in doc['openings']if a['permit']];j=row['turn']
        close,=[a for a in lines(p/'finish/trajectory.csv.qualification')if int(a['current'])and int(a['turn'])==j]
        work=1000*float(close['actual_work_J']);need=1000*float(close['required_J'])
        assert row['verified'] and work>need and doc['first_seat']
        data.update(at=j,open=row['open'],first=doc['first_seat']['index'],margin_mJ=work-need,
                    clearance_mm=doc['geometry']['min_gap_mm'])
        details.extend(['',f'## {name} 1485','',
           f"第 {actual[0]} 动作触发保护，第 {reset[0]} 动作复位。第 {data['first']} 动作首次抵肩。第 {j} 抓通过做功及卸载复核，第 {row['open']} 动作获得释放许可。保护触发后的重新抓持包含在这一次起步内。", '',
           f"仿真腕部信号积分得到的做功为 {work:.3f} mJ，原程序要求超过 {need:.3f} mJ，余量 {work-need:.3f} mJ。整程中原指节与法兰间隙下界为 {data['clearance_mm']:.3f} mm。离手 60 秒中的 460,800 步都保持工作牙、止口、密封和 128 对接合，手指没有再接触。",'',
           f'[保护时序](记录/{t}/保护事件时序.json) · [撤手证据](记录/{t}/撤手观测.json) · [装配和载荷](记录/{t}/整程.json) · [接触力口径](记录/{t}/指力口径.json)'])
        compare=o/'复位整程-P76.json'
        if compare.exists():
            w=read(compare);assert w['prior_and_rerun'][1]['grade']==data['trial']
            details[-1]+=f" · [新旧轨迹逐步核对](记录/{t}/复位整程-P76.json)"
            data['common']=w['overlap_all_steps'];data['reader']=sha(compare)
    out+=details+['','## 能说明的范围','',
      '表中峰值是单指所有接触力的矢量和模长，包含第一次保护前的历史。法向力的正值合计、单接触点法向力、控制器估计量和手册指尖操作力是不同量。保护后可恢复与全程没有过载是两项不同结果。','',
      '[原始五种来料的十次成功](../P76/README.md)属于 P76。新旧版本在同一供件上的结果不能合并为同一个算法的成绩。P77 尚沿用原寻键后坐标补偿，[P78](../P78/统一控制说明.md)单列换轴修正。均为 J599 S5-C 满针模型的仿真实验，不代表实物扭矩已标定。','']
    write(folder/'复位整程表.json',dict(v=v,program=cfg['root'],controller=registered(v),trials=cases,
          source=sha(Path(__file__)),passed=sum(x['approved']for x in cases.values())))
    (folder/'README.md').write_text('\n'.join(out))
if __name__=='__main__':assert __debug__;gather(sys.argv[1])
