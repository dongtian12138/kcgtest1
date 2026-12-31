"""Document the five externally configured search envelopes and measured
handoffs. Deliberately separate ring-to-body turn, ring-to-socket feed,
body-to-socket feed, free hand returns and the search unstick count."""
from 支点 import *
def export(u,v):
    root=BASE.parent/v
    data=read(root/'实参.json')
    items=[]
    for r in data['data']:
        name=r['name'];fn=name+'.json';area=u/v/'新策略/联试整程/整程'/name
        trial=root/'地面/整程'/fn
        x=read(trial);results=area/'result.json'
        assert sha(results)==x['receipt']['trial_result']
        q=read(results);events=q['contact_history']['events']
        assert q['contact_history']['bypass_attempts']==sum(a['name']=='unstick'for a in events)
        motion=root/'地面/反向运动'/fn;turn=read(motion)
        assert turn['earlier_result']==sha(results) and len(turn['segments'])==x['turns']==q['n_turns']
        items.append(dict(tag=name,record=sha(trial),log=sha(results),split=sha(motion),controller=r['controller'],
            configured_half_width_deg=r['cell']['half_arc_deg'],configured_budget_s=r['cell']['seconds'],
            permitted_twist_deg=r['cell']['cable_turn_deg'],selected_center_deg=r['route']['selected'],
            unstick_s=[z['absolute_s']for z in events if z['name']=='unstick'],recenter=q['contact_history']['guide_retries'],
            handoff_mm=q['handoff_mm'],net_ring_body_deg=q['net_nut_deg'],turns=q['n_turns'],
            approach=[{k:row[k]for k in ['action','hand_socket_deg','ring_socket_deg','ring_body_deg','ring_socket_mm','body_socket_mm']} for row in turn['segments'][:3]],
            loaded_returns=turn['loaded_reverse_command']))
    out=dict(readback=sha(Path(__file__)),registration=sha(root/'统一登记.json'),actual=sha(root/'实参.json'),
        rows=items,note='Search release attempts, force guard and final opening are separate. Handoff depth is an observed state, not a fixed grant. Net spin relative to the body, no inference of real screw feed.')
    write(root/'起扣与交接.json',out)
    return out
def verify(v):
    root=BASE.parent/v;report=read(root/'起扣与交接.json');actual=read(root/'实参.json')
    assert report['readback']==sha(Path(__file__))and report['registration']==sha(root/'统一登记.json')and report['actual']==sha(root/'实参.json')
    for a,b in zip(report['rows'],actual['data'],strict=True):
        key=a['tag']+'.json';d=root/'地面';f=d/'整程'/key;s=read(f)
        assert a['tag']==b['name']and a['controller']==b['controller']
        assert a['record']==sha(f)and a['log']==s['receipt']['trial_result']
        assert a['configured_half_width_deg']==b['cell']['half_arc_deg']and a['configured_budget_s']==b['cell']['seconds']
        assert a['permitted_twist_deg']==b['cell']['cable_turn_deg']and a['selected_center_deg']==b['route']['selected']
        y=d/'反向运动'/key;z=read(y)
        assert a['split']==sha(y)and z['earlier_result']==a['log'] and a['turns']==s['turns']
        assert a['loaded_returns']==z['loaded_reverse_command']
        for h,l in zip(a['approach'],z['segments'][:3],strict=True):
            assert all(l[k]==n for k,n in h.items())
    return report['rows']
def explain(v):
    r=verify(v)
    lines=['','## 寻键、交接与实际进给','',
      '各工况沿用各自的来料与外部任务预算。寻键中心由同一控制器按线束和机构余量选择。解卡次数来自寻键事件，力度保护的次数另计。交接深度按实际记录列出。','',
      '| 工况 | 寻键全宽 ° | 中心偏移 ° | 寻键时限 s | 寻键解卡 | 交接深度 mm | 螺母相对本体净转 ° |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for a in r:
        lines.append(f"| {a['tag']} | {2*a['configured_half_width_deg']:.0f} | {a['selected_center_deg']:.0f} | {a['configured_budget_s']:.0f} | {len(a['unstick_s'])} | {a['handoff_mm']:.3f} | {a['net_ring_body_deg']:.2f} |")
    if not any(t['loaded_returns']for t in r):
        lines+=['','五组均没有带载反向主旋。开手回腕和带载回拧的力学过程有区别。此次试验没有验证样件换向时约 60° 的空程。']
    example=max(r,key=lambda t:t['net_ring_body_deg'])
    a,b,c=example['approach']
    lines+=['',f"以净转角最大的 {example['tag']} 为例，前两次主旋的外环相对座转角合计 {a['ring_socket_deg']+b['ring_socket_deg']:.2f}°。只统计这两段主旋，本体对座的轴向位移合计 {a['body_socket_mm']+b['body_socket_mm']:+.3f} mm，外环对座合计 {a['ring_socket_mm']+b['ring_socket_mm']:+.3f} mm。第三次主旋的本体进给为 {c['body_socket_mm']:+.3f} mm。正号表示向插座推进。不能按累计转角乘以导程推定到位。详见[各组的实际运动记录](起扣与交接.json)。"]
    return lines
if __name__=='__main__':
    assert __debug__;u=Path(sys.argv[1]).resolve();v=sys.argv[2]
    export(u,v);print(*explain(v),sep='\n')
