"""Generate the A4 record of sample identification and assembly tests.
All motion figures, counts, depths and peaks are read from the released files.
"""
from pathlib import Path
import csv,html,json,math,sys
from 构建 import root,V,H,csvrows,read,plots,group
from string import Template
import numpy as np
S=V/'静摩擦';M=root.parent/'TE-D38999-J35-M3'
folder=root/'构建/核验';folder.mkdir(exist_ok=True,parents=True)
ink='#193d49';muted='#53707c';teal='#006d68';rust='#b65322'
def label(x,y,s,c=muted,anchor='start',size=12):
    return f'<text x="{x}" y="{y}" fill="{c}" text-anchor="{anchor}" font-size="{size}">{html.escape(str(s))}</text>'
def box(x,y,w,h,color):
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{color}"/>'
def svg(w,h,items):
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="font-family:Noto Sans CJK SC, sans-serif">'+''.join(items)+'</svg>'
def chart(a):
    w=696;h=268;pieces=[]
    tm=a['time'];f,r=a['lines']['A']
    for name,y,color,item in [('旋紧',23,teal,f),('旋松',142,rust,r)]:
        pieces.append(label(0,y,name,color,size=15))
        time=np.array(tm);vel=np.array(item['curve'])[:,0]
        X=lambda t:50+637*t/478.
        Y=lambda v:y+81.-v*8.45
        for value in (0,4,8):
            pieces.append(box(50,Y(value),637,.7,'#c7d8db'))
            pieces.append(label(39,Y(value)+4,value,anchor='end'))
        points=' '.join('%.2f,%.2f'%(X(t),Y(v))for t,v in zip(time,vel))
        pieces.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.35" stroke-linejoin="round"/>')
        for i,j in item['pauses']:pieces.append(box(X(tm[i]),Y(0)+7,X(tm[j-1])-X(tm[i]),3,color))
    for tick in [0,100,200,300,400]:
        pieces.append(label(X(tick),254,tick,anchor='middle'))
    pieces.append(label(686,254,'时间  ms',anchor='end'))
    pieces.append(label(686,14,'螺套实际角速度  rad/s',anchor='end'))
    return svg(w,h,pieces)
def row(values,head=False):
    t='th'if head else 'td'
    return '<tr>'+''.join(f'<{t}>{html.escape(str(x))}</{t}>'for x in values)+'</tr>'
def table(head,rows,style=''):
    return '<table class="'+style+'"><thead>'+row(head,True)+'</thead><tbody>'+''.join(row(r)for r in rows)+'</tbody></table>'
def status(code):
    return {'SEATED_AND_LOADED':'保持通过','SEATED_THEN_RELAXED':'曾抵实后卸载','STOP_ROTATION':'旋拧中止',
        'INCOMPLETE':'未完成','STOP_KEY':'寻键中止','STOP_TRANSFER':'交接中止'}.get(code,code)
def fmt(n,places=3):
    return '—'if n is None else f'{n:.{places}f}'
def make(preview):
    data=plots('静摩擦')
    labels=['J599 A · 空孔','J599 B · 仅装孔','J599 C · 装齐','TE · 装齐']
    motion=[]
    for name,key in zip(labels,['A','A','C','TE']):
        x,y=data['lines'][key]
        motion.append([name,x['dwells'],y['dwells'],fmt(y['longms'],2),fmt(x['travel'],2),fmt(y['travel'],2)])
    cases=group('静摩擦')
    if not cases:
        raise RuntimeError('eight pairs of runs required')
    results=[]
    for x in cases:
        code,pose,*_=x['id'].split('_')
        name=code+' '+{'uniform':'全周','local':'局部','edge':'边缘'}[pose]+('预设'if code=='1867'else'')
        row=[name,status(x['old'])]
        for k in ['C','TE']:
            v=x[k];row.extend([fmt(v['gap'])if v['gap']is not None else status(v['status']),fmt(max(v['N']),2)])
        results.append(row)
    passed=[sum(x['old']=='SEATED_AND_LOADED'for x in cases)]+[sum(x[k]['status']=='SEATED_AND_LOADED'for x in cases)for k in ['C','TE']]
    complete=[q[k]for q in cases for k in ['C','TE']if q[k]['hold']is not None]
    no=[q[k]for q in cases for k in ['C','TE']if q[k]['hold']is None]
    assert len(complete)+len(no)==16
    def span(k):
        a=[x[k]['gap']for x in cases if x[k]['gap'] is not None]
        return fmt(min(a))+'–'+fmt(max(a))
    cases2042=[]
    for name,fn in zip(labels,['B4-A-16-2042-local','B4-B-16-2042-local','C_2042_local','TE_2042_local']):
        row=read(S/'地面'/fn/'证据.json')['summary']
        cases2042.append([name,*[fmt(row[f'peak_normal_{i}_N'],2)for i in (1,2,3)],fmt(row['handoff_mm']),fmt(row['end_mm'],4),fmt(row['hold_min_shoulder_N'],2)])
    source=csvrows(V/'原件索引.csv')
    def refs(seq):
        return '　'.join('<a href="'+html.escape(source[i-1]['公开出处'])+'">'+s+'</a>'for i,s in seq)
    labels={'C':'J599 C','TE':'TE'}
    win=[]
    for k in ['C','TE']:
        files=list((S/'固定指令').glob(k+'_2042_local_*.json'))
        if len(files)!=1:raise RuntimeError('expected one current short window per reference case')
        a=read(files[0]);s=a['observations'];i=a['finger']-1
        assert a['original_window_exact']and a['original_action_exact']
        win.append([labels[k]+' · F'+str(i+1),fmt(s[0]['summary']['normal'][i],2),fmt(s[-1]['summary']['normal'][i],2),
            f"{s[-1]['hz']:,}",fmt(s[0]['summary']['mean_5ms_N'][i],2),fmt(s[-1]['summary']['mean_5ms_N'][i],2)])
    kit=csvrows(S/'L/按实手编号.csv')
    if not preview:assert len(kit)==4
    rows=[]
    for t in sorted(kit,key=lambda v:(v['part'],int(v['cores']))):
        rows.append([labels[t['part']],t['cores'],t['status'],*[fmt(float(t[f'normal_kit_{i}_N']),2)for i in [1,2,3]]])
    p=Template((Path(__file__).with_name('印刷版.html')).read_text())
    rendered=p.substitute(edition='内部排版检查' if preview else '装配模型核验',artJ=(H/'视图/渲染/R2_profile.png').as_uri(),
       artT=(M/'视图/渲染/M3_separated.png').as_uri(),left=(H/'视图/渲染/R2_lock.png').as_uri(),
       right=(M/'视图/渲染/M3_lock.png').as_uri(),curve=chart(data),
       dwell=table(['配置','旋紧次数','旋松次数','松向最长 ms','旋紧实转 °','旋松实转 °'],motion),
       trials=table(['来料','旧 TE 原判','J599 差 mm','峰 N','TE 差 mm','峰 N'],results),old=passed[0],C=passed[1],TE=passed[2],total=len(complete),halt=len(no),
       cg=span('C'),tg=span('TE'),covered=sum(q['cover']>=0 for q in complete),pairs=sum(q['pairs']==128 for q in complete),
       unloaded=sum(q['hold']==0 for q in complete),withdrawn=sum(q['withdrawn']for q in complete),
       forces=table(['配置','F1','F2','F3','交接 mm','末深 mm','止口 N'],cases2042),
       window=table(['事件','原峰 N','加密峰 N','加密频率 Hz','原均值 N','加密均值 N'],win),
       hand=table(['模型','出线芯数','原程序结果','套件 1','套件 2','套件 3'],rows),
       sources1=refs([(1,'郑州使用说明书'),(2,'TE 料号表'),(3,'孔位表'),(4,'互配尺寸')]),
       sources2=refs([(10,'J599 端齿图例'),(11,'斜齿方向差'),(12,'TE 双排弹片专利')]),
       sources3=refs([(1,'J599 操作要求'),(4,'D38999 总规范'),(5,'插座尺寸'),(6,'插头尺寸')]))
    (folder/'报告.html').write_text(rendered)
if __name__=='__main__':make('--preview'in sys.argv)
