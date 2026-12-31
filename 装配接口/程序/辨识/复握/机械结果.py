"""Publish only measured full runs with an independently checked extension.
The original grade is always shown. No rate is inferred from repeated inputs."""
from pathlib import Path
import hashlib,json,sys,csv
here=Path(__file__).resolve().parent;root=here.parents[2];v=root/'验证/换抓'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get():
    rows=[]
    for variant,title,tag in [('静置','复探前复核','A_L01'),('提前','提前换抓','A_L05'),('联试','余隙复证','A_L09')]:
        o=v/(variant+'验证')/'地面';t=tag+'.json'
        if not (o/'离手保持'/t).exists():continue
        sources={}
        def item(s):
            f=o/s/t
            sources[s]=sha(f)
            return read(f)
        a=item('整程');long=item('离手保持');w=item('手臂安装');air=item('腕座净空')
        film=item('显示回读');cont=item('全程止推');ts=item('步末反力');lost=item('瞬时失载')
        assert w['frames']==film['frames']and w['rigid_error_mm']<1.e-6 and not air['unresolved']
        assert a['native_ok']and not a['part_of_registered_L_score']and a['original_evaluator_unchanged']
        assert cont['records']==a['steps']and ts['steps']==a['receipt']['late']and ts['matching_pressure']
        assert film['trial']==a['receipt']['trial_manifest']
        assert long['evidence']==a['receipt']['trial_result']and long['rows']==460800 and long['score_unchanged']==a['grade']
        assert len(long['streams'])==8 and all(x['matched'] and x['sha']==x['source']for x in long['streams'].values())
        assert not long['wire_touches']and not long['hand_steps']and not long['fixture_steps']
        assert not a['pin_pairs']and a['variant']=='A' and not a['checks']['pins_and_threads_retained']
        blocked=[k for k,x in a['checks'].items()if not x]
        if a['mechanical_observation']:assert blocked==['pins_and_threads_retained']
        h=long['windows'][-1];assert h['total']==460800 and h['to_s']==60
        f=a['forces'];hold=long['observed']and h['supported']and a['mechanical_observation']
        pulse=next((o/'瞬态').glob(tag+'_peak_*.json'),None);fine=None
        if pulse:
            q=read(pulse);assert q['case']==tag and q['unchanged'] and q['rows'][-1]['factor']==64
            sources['峰值短窗']=sha(pulse)
            fine=dict(action=q['stage'],peak=max(q['rows'][-1]['peak_N']),primary=max(q['rows'][0]['peak_N']),
                   average1=max(q['rows'][-1]['average_peak_1ms_N']),average10=max(q['rows'][-1]['average_peak_10ms_N']))
        rows.append(dict(folder=variant,name=tag,case=a['case'],method=title,model=a['model'],controller=a['controller'],
            steps=a['steps'],elapsed=a['elapsed'],pin=a['pin_pairs'],grade=a['grade'],without=blocked,passed=a['passed'],
            turns=a['turns'],arm_mm=a['actual_retreat_mm'],force=f['峰N'],ms100=f['窗口峰100msN'],time30=f['任一超30秒'],time15=f['任一超15秒'],
            stop3=a['force_check']['stop_min_N'],stop60=h['low_stop_N'],thread60=h['low_thread_N'],observed=hold,bad=h['bad_steps'],
            matching=long['shared_steps'],zero=lost['positive_ring_0_to_3'][0],frames=film['frames'],wrist_gap=w['rigid_error_mm'],
            fine=fine,mechanical3=a['mechanical_observation'],source=sources))
    return rows
def render(rows):
    ok=[x for x in rows if x['observed']]
    count=len(set(x['case']for x in ok))
    cases=sorted(v.glob('**/地面/整程/A_L*.json'))
    qualified=[]
    for f in cases:
        t=read(f)
        if not t['mechanical_observation']:continue
        h=read(f.parent.parent/'离手保持'/f.name)
        assert h['evidence']==t['receipt']['trial_result']and h['observed']
        qualified.append(t['name'])
    assert set(qualified)==set(t['name']for t in ok)
    result=['# 地面装配核验','',
        f'**J599 无针空座有 {count} 种来料完成了从托盘抓取到撤手，并在离手后保持承载 60 秒。** 这些来料使用不同的控制版本，属于开发验证。满针 J599、满针 TE 和无针有金属插孔版尚无整程通过记录。','',
        f'在 {len(cases)} 条无针空座开发整程记录中，共 {len(qualified)} 条达到上述机械条件。A05 有两个版本，表中只列提前换抓版本，另一条记录见[完整对照](地面算法验证.html)。多次使用同一来料，不能据此估算独立成功率。','',
        '原 L 把 128 对针孔承载纳入终判。下列无针样件保留原判，另看实际撤离、止口及螺纹承力。每个整程都由同一次模拟连续完成。延长观察从最后一个撤手存档独立续算，必须先与原整程末段八路信号完全一致。','',
        '[整程与局部动作](地面算法验证.html) · [误放行反例](误放行与复证.md) · [两种满针件](满针传矩.md) · [力矩上界](传矩判别.md) · [换向和步长](换向与力峰.md)','',
        '| 来料与控制 | 原判 | 正旋段 | 撤手提升 mm | 末 3 秒最低止口 N | 60 秒最低止口 N | 60 秒最低螺纹 N |',
        '|---|---|---:|---:|---:|---:|---:|']
    for t in rows:
        prefix='验证/换抓/'+t['folder']+'验证/地面/'
        k=t['name'];a=t['method']
        result.append(f"| [{k} · {a}]({prefix}整程/{k}.json) | {t['grade']} | {t['turns']} | {t['arm_mm']:.2f} | {t['stop3']:.2f} | [{t['stop60']:.2f}]({prefix}离手保持/{k}.json) | {t['thread60']:.2f} |")
    result+=['','## 三指受力','',
        '原记录按实体手的 F1、F2、F3 顺序列出。三根手指的各自最大值可能在不同时间发生。累计时长取任一指超过参考值的时间并集。','',
        '| 来料 | 全程单指瞬时峰 F1 / F2 / F3 N | 最高 100 ms 均值 N | 超 15 N 秒 | 超 30 N 秒 | 正旋三指同时无环载步数 |',
        '|---|---:|---:|---:|---:|---:|']
    for t in rows:
        f=' / '.join('%.2f'%x for x in t['force'])
        result.append(f"| {t['name']} | {f} | {max(t['ms100']):.2f} | {t['time15']:.3f} | {t['time30']:.4f} | {t['zero']} |")
    result+=['','15 N 来自 K 项目摘录的 R5 手册指尖操作力，30 N 是 L 项目登记的本轮单指合力分析参考，均不应解释成已通过的真机保护测试。部分力峰随时间步变化明显。','',
        '最高合力与数值步长、短窗恢复时刻都有关。A09 的 14 段细化详见[换向与力峰](换向与力峰.md)。','',
        '## 验证边界','',
        '地面模型采用 L 线束、手腕和工作台。通过试提、接触寻键、柔顺交接、换抓和实际开手撤离。三秒末窗之后的延长观察也检查手指和固定法兰是否承力。未将冻结画面、局部恢复或同一来料的重复版本计入成功件数。','',
        'J599 S3 尚不能解释实物无针样件反向时外环和本体都不进退的约 60° 空程。接触、密封及驱动数据未完成实物标定，仿真结果不能直接用于真机放行。','',
        '[完整摘要与文件指纹](验证/换抓/地面保持.json) · [离线核验入口](地面算法复核.py)','']
    return '\n'.join(result)
def update(check=False):
    rows=get()
    assert len(rows)>0 and len({x['case']for x in rows})==len(rows)
    text=render(rows)
    doc=dict(script=sha(Path(__file__)),grade_unchanged=True,mechanical=[t['name']for t in rows if t['observed']],
             simulation_only=True,runs=rows)
    f=v/'地面保持.json';m=root/'地面装配核验.md'
    if not check:
        f.write_text(json.dumps(doc,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
        m.write_text(text)
    assert read(f)==doc and m.read_text()==text
    print('离手承载与唯一来料',doc['mechanical'])
if __name__=='__main__':assert __debug__;update('--check'in sys.argv)
