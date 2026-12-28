"""Attach case-specific event jumps to the existing offline replay, without rebuilding dynamics."""
from pathlib import Path
import json,html
R=Path(__file__).resolve().parents[1]
names={'D':'反转进展估计'}
def title(s,p):
    g='D';n=p.name
    s=s.replace('带线连接器的盲扫和旋紧','TE D38999 M2 · '+n).replace('带线连接器 · 触觉寻键与旋紧',n+' · D 版基线')
    s=s.replace('地面仿真　/　双相机粗定位　/　触觉寻键　/　三指旋紧',g+'　'+names[g]+'　/　地面 1g　/　后段 7,680 Hz　/　牙面 0.400 ms')
    s=s.replace('</title>',' · '+g+'</title>')
    s=s.replace('</head>','''<style>#turnjump.show{flex-wrap:wrap;height:auto}#turnjump button{flex:0 0 auto}
    .stepsbar{background:#e4f1ef;padding:9px 12px;border-radius:9px;margin:0 0 13px;display:flex;align-items:center;gap:8px 10px;flex-wrap:wrap;font-size:13px}
    .stepsbar button{padding:4px 9px;font-size:12px}.stepsbar a{color:#145870;text-decoration:none;font-weight:600}
    .stepsbar output{color:#114a47;font-size:13px;flex:1 0 200px}.stepsbar b{margin-right:4px}
    </style></head>''')
    s=s.replace('</header>',"""</header><div id="extsteps" class="stepsbar" aria-label="试验事件"></div>""")
    return s
def enrich(v,meta):
    g='D';n=v.name
    ctr=json.loads((R/'results/选例'/n/'controller.json').read_text())['turns']
    geo=json.loads((R/'results/选例'/n/'stop.json').read_text())
    init=meta['t1']
    events=[]
    def add(t,txt,info,tab='twist',view='hand'):
        events.append(dict(t=t,label=txt,info=info,tab=tab,view=view))
    for a in ctr:
        if a['reverse_state']:
            add(init+a['start']/7680,'反转','反向传动比例由腕扭矩随实测转角的周期性估计，实转角只供事后查看。','rotation')
        if a['changed_reference'] and a['attempt']<len(ctr) and not any(u['label']=='参考修正' for u in events):
            u=init+a['end']/7680+.25
            add(u,'参考修正',f"第 {a['attempt']} 段后，下次重抓参考为 {a['reference']:.3f} mm，按旧规则累计指令为 {a['nominal_mm']:.3f} mm。",'depth')
    add(init+ctr[-1]['start']/7680,'末转','最后一个旋进段。螺母角度和工件位置只用于复核。','rotation')
    if 'open_step' in geo:add(init+geo['open_step']/7680,'开始放开','这是放开螺母的起点。撤手后的保持结论另按全频记录检查。','load','cut')
    caption='末窗观察' if 'open_step'in geo else '结束记录'
    add(meta['end'],caption,'在原评分下核对末窗。' if 'open_step'in geo else '这条轨迹未执行最终撤手。','load','cut')
    meta.update(review=events)
    return (R/'scripts/events.html').read_text()
