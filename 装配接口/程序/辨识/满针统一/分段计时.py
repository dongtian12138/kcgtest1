"""Measured wall times versus the upper bound from skipping the prefix.
These are costs of different amounts of work. No solver speed claim."""
from 进度 import *
def run(v):
    table=read(O/v/'统一实跑表.json')
    z=spec(v);rows=[];start=[];finish=[]
    for t in table['main']:
        p,g,o=paths(v,t);reg=read(o/'登记.json')
        manifest=read(p/'manifest.json');proof=read(o/'原生复核.json')
        assert proof['manifest']==sha(p/'manifest.json')and proof['code']==read(o/'整程.json')['program'] and proof['program']==reg['program']==z['root']
        clock=read(p/'timing.json')
        assert sha(p/'timing.json')==manifest['timing.json']
        assert not clock['includes_reuse']and reg['from_tray']
        flags=read(p/'input.json')
        assert not any(flags[k]for k in ('reuse','branch','from_grasp','parent','entry_only','pickup_only'))
        A=clock['prefix_s'];B=clock['through_release_s']-A;C=clock['review_s']
        assert min(A,B,C)>0 and B>=read(p/'finish/end.json')['wall']-.01
        stamps=[json.loads(line)for line in p.with_suffix('.ndjson').read_text().splitlines()]
        when=datetime.datetime.fromisoformat(reg['started'])
        done=datetime.datetime.fromtimestamp((p/'manifest.json').stat().st_mtime,datetime.timezone.utc)
        seconds=(done-when).total_seconds()
        assert abs(A+B+C-seconds)<30 and datetime.datetime.fromisoformat(stamps[0][0])<=done
        start.append(when);finish.append(done)
        rows.append(dict(t=t,id=reg['case'],lab=reg['lab'],registered=sha(o/'登记.json'),
                  timing=sha(p/'timing.json'),manifest=proof['manifest'],setup_s=clock['setup_s'],
                  earliest=stamps[0][0],manifest_written=done.isoformat(),
                  disk_min_GiB=min(m[1]for m in stamps),ram_min_GiB=min(m[2]for m in stamps),
                  prefix_s=A,execution_s=B,review_s=C,main_s=A+B+C,optimistic_reuse=(A+B+C)/(B+C)))
    total=sum(r['main_s'] for r in rows)
    left=sum(r['prefix_s'] for r in rows)
    active=(max(finish)-min(start)).total_seconds()
    info=dict(v=v,code=z['root'],algorithm=sha(Path(__file__)),input=sha(O/v/'统一实跑表.json'),
             stages=rows,total_job_s=total,through_handoff_s=left,from_handoff_s=sum(r['execution_s']for r in rows),
             verification_s=sum(r['review_s']for r in rows),earliest_to_last_s=active,mean_overlap=total/active,
             includes_extended_hold=False,includes_reuse=False,prefix_fraction=left/total,optimistic_ratio=total/(total-left))
    note=['# 取件、寻键和旋进各用多少时间','',
      f"{v} 原始十次正式主试累计 {total/60:.2f} 个进程分钟。各进程有重叠，第一项登记至最后一份清单写完约 {active/60:.2f} 分钟。累计时长与这段墙钟时间之比为 {total/active:.2f}。它反映平均有几项主试同时在跑。没有同机逐项串行对照，不能将它当作并行加速倍数。",'',
      f"累计取件至寻键交接前 {left/60:.2f} 分钟，交接至撤手 {info['from_handoff_s']/60:.2f} 分钟，主试内轨迹和几何复核 {info['verification_s']/60:.2f} 分钟。若前段完全免费，后两段用时不变，累计时间最多减少 {100*left/total:.2f}%，相当于 {info['optimistic_ratio']:.3f} 倍。此处未计入独立的原生回读、三指复算、动画回放和离手延长至 60 秒的计算。",'',
      '|试验|环境|前段 min|交接到撤手 min|主试内复核 min|合计 min|仅省前段的理想倍数|',
      '|---|---|---:|---:|---:|---:|---:|']
    for r in rows:note.append("|{t}|{lab}|".format(**r)+'|'.join(f"{r[k]/60:.2f}"for k in ('prefix_s','execution_s','review_s','main_s'))+f"|{r['optimistic_reuse']:.3f}|")
    note+=['','## 把计算花在确实改变的动作上','',
      '当只改一抓的动作，先从该抓之前的完整状态重算，并核对分歧前的高频记录。更改寻键与旋进交接坐标时，必须从交接处或更早求解，不能拿已经按旧倾角落指的末段代替整程。换皮肤、压力模型和旋进前的控制程序时也要重新检查可复用范围。','',
      '下表比较同一供件的一次完整主试和一次已经编译好的未计分短段。短段用时从登记开始，到本次积分器的运行记录写出为止。供件、控制变化和其他并发任务会影响用时。两条轨迹计算量不同。','',
      '|运行|独立主试 min|短段范围|短段 min|主试用时与短段用时之比|','|---|---:|---|---:|---:|']
    examples=[]
    for a,t,key in [('P77','C_H01','试段/return_on_rise/C_H01_223_228'),('P76','C_L01','试段/reserve_work/C_L01_193_198')]:
        root=D/a/key;pilot=(O/a/key).with_suffix('.json')
        if not pilot.is_file():continue
        q=read(root/'登记.json');report=read(pilot);run=root/'记录/run.json'
        assert not q['from_tray']and not q['scored'] and report['inputs']==sha(root/'登记.json')
        assert not read(run)['warnings']and q['case']==t
        start0=datetime.datetime.fromisoformat(q['time'])
        end=datetime.datetime.fromtimestamp(run.stat().st_mtime,datetime.timezone.utc)
        elapsed=(end-start0).total_seconds()
        f=paths(a,t)[0]/'timing.json';k=read(f);assert not k['includes_reuse']
        duration=k['through_release_s']+k['review_s']
        assert elapsed>0
        measured=dict(v=a,t=t,start=q['start'],requested_through=q['end'],actual_through=max(int(x['index'])for x in lines(root/'记录/trace.csv.forces')),
                  pilot=sha(pilot),trial=sha(f),required_main_s=duration,performed_segment_s=elapsed,ratio=duration/elapsed,
                  start_utc=q['time'],finish_utc=end.isoformat(),run=sha(run))
        examples.append(measured)
        note.append(f"|[{a} {t}](../{a}/{key}.json)|{duration/60:.2f}|{q['start']} 至 {measured['actual_through']}|{elapsed/60:.2f}|{duration/elapsed:.2f}|")
    info['illustrative_segments']=examples
    note+=['','源码编译、冷启动和短段归档不含在上表的短段计时中。所有正式成绩仍要求独立托盘起步、原生复核和离手 60 秒保持。重用代码缓存、动作重算和完整装配的性能须分开报告。','',
        '[各段耗时、登记和资源摘要](分段计时.json) · [核对程序](../../../程序/辨识/满针统一/分段计时.py)']
    write(O/v/'分段计时.json',info)
    (O/v/'分段计时.md').write_text('\n'.join(note)+'\n')
    print('job_min',total/60,'span_min',active/60,'optimistic',total/(total-left),'examples',[(x['v'],round(x['ratio'],3))for x in examples])
if __name__=='__main__':assert __debug__;run(sys.argv[1])
