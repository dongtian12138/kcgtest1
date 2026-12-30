"""Regenerate the report from accepted L trajectories only. No private images
or hand geometry are embedded. All reported counts include stopped trials."""
from pathlib import Path
from collections import Counter
import json,math,csv,hashlib,html,sys,argparse,statistics
here=Path(__file__).resolve().parent
ad=here.parents[2];root=ad.parent;V=ad/'验证';P=V/'L整程';E=V/'L定版'
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def f(x,n=2):return '—'if x is None else f'{x:.{n}f}'
def safe(x):return html.escape(str(x))
def link(a,url):
    return f'<a href="{html.escape(url,quote=True)}">{safe(a)}</a>'
def panel(t,warn=False):return '<div class="panel'+(' warn'if warn else '')+'">'+t+'</div>'
def stats(*args):return '<div class="stats">'+''.join('<div><b>'+str(a)+'</b><label>'+b+'</label></div>'for a,b in args)+'</div>'
def table(head,data,cls=''):
    assert all(len(r)==len(head)for r in data)
    def row(r,t='td'):return '<tr>'+''.join(f'<{t}>{q}</{t}>'for q in r)+'</tr>'
    return '<div class="table"><table class="'+cls+'"><thead>'+row(head,'th')+'</thead><tbody>'+''.join(row(r)for r in data)+'</tbody></table></div>'
def image(name,alt):
    pre='J599-S3' if name.startswith('S3')else'TE-D38999-J35-M3'
    ref=f'../{pre}/视图/渲染/{name}.png'
    assert (ad/ref).is_file()
    return f'<figure><img src="{ref}" alt="{alt}"><figcaption>{alt}</figcaption></figure>'
def pair(a,b):return '<div class="grid">'+a+b+'</div>'
def heading(t,txt,first=False):
    k='h1'if first else'h2'
    return f'<{k}>{t}</{k}><p class="intro">{txt}</p>'
def sheet(k,t,body,box):
    number=len(box)+1
    box.append(f'<section class="sheet" id="page{number}"><header><b>J35　/　L 双环境核验</b><span>{t}</span><em>{number:02d}</em></header><div class="content">{body}</div><footer><span>{k}</span><span>J599 S3.0　·　TE M3.1　　{number:02d}</span></footer></section>')
def fig(s,h,label):
    return f'<figure class="chart"><svg viewBox="0 0 648 {h}" role="img" aria-label="{safe(label)}" xmlns="http://www.w3.org/2000/svg">{s}</svg><figcaption>{label}</figcaption></figure>'
def line(x,y,v,w,col='#cedbd7',size=1):
    return f'<path d="M{x} {y}L{v} {w}" stroke="{col}" stroke-width="{size}" fill="none"/>'
def txt(x,y,t,anchor='start',col='#27454e',size=12):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{col}">{safe(t)}</text>'
def dot(x,y,col,r=4):return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{col}"/>'
def blocks(d):
    x=lambda a:59+1.45*a
    svg=''
    for n in [0,60,120,180,240,300,360]:
        svg+=line(x(n),20,x(n),133)
        svg+=txt(x(n),151,str(n)+'°','middle')
    for i,(key,v)in enumerate(d.items()):
        y=37+40*i
        svg+=line(x(0),y,x(v['angle_to_exit_deg']),y,'#9fb8b6',3)+txt(13,y+4,key)
        svg+=line(x(v['contact_to_clear_deg']),y-7,x(v['contact_to_clear_deg']),y+7,'#426778',2)
        for u in v['loosen']['events']:
            if u['kind']!='行程中':continue
            xx=x(u['deg'])
            svg+=dot(xx,y,'#b35928',5)+txt(xx+9,y+4,f(u['deg'],1)+'°')
    return fig(svg,160,'橙点为旋松途中近停的起始角，短竖线为螺纹脱开判据，灰线延伸到两端分离。零度从旋松指令开始计算。')
def pressure_plot(rows):
    colors=['#a2491c','#006c5d','#416791']
    s='';ys=lambda v:188-v*1.825
    for i in (0,20,40,60,80):
        s+=line(50,ys(i),625,ys(i))+txt(40,ys(i)+4,str(i),'end')
    s+=txt(12,18,'N')
    for i,y in enumerate(rows):
        x=55+i*93
        s+=txt(x,209,str(y[0])+'×','middle')
    for slot,name in ((1,'瞬时'),(2,'1 ms'),(4,'100 ms')):
        col=colors[(1,2,4).index(slot)]
        j=270+(1,2,4).index(slot)*115
        s+=line(j,15,j+17,15,col,3)+txt(j+23,19,name)
        for i,row in enumerate(rows):
            x=55+i*93;y=ys(row[slot])
            if i:s+=line(x-93,ys(rows[i-1][slot]),x,y,col,2.3)
            s+=dot(x,y,col,3.5)
            if slot==1:s+=txt(x,y-9,f(row[slot],1),'middle',col,11)
    return fig(s,217,'校正后 J599 满针地面 L01 的 F1，同一段约 120 ms 的电机指令。1× 为 7,680 Hz。全程每指最高值见逐例表。')
def grade(x):
    return {'SEATED_AND_LOADED':'通过','STOP_PICKUP':'取件中止','STOP_GUARD':'保护中止','STOP_ROUTE':'路径中止',
         'STOP_KEY':'寻键中止','STOP_ROTATION':'旋进中止','STOP_TRANSFER':'交接中止','SEATED_THEN_RELAXED':'抵肩后卸载',
         'INCOMPLETE':'未完成','STOP_RELIEF':'卸载中止','STOP_RELEASE':'释放中止','STOP_TURN':'旋拧中止','STOP_UNRESOLVED':'开指中止'}.get(x,'未通过')
def cell(q):
    if not q:return ['待核验','—','—']
    end=grade(q['outcome'])
    if q['pass_all']:end='<strong>'+end+'</strong>'
    maxn=max(q['force'][0]);name='F'+str(q['force'][0].index(maxn)+1)
    peak=f(maxn,1)+' / '+name
    if maxn>30:peak='<span class="alert">'+peak+'</span>'
    return [end,peak,f(max(q['force'][3]),1)]
def byenv(doc,env):
    vals=doc['data'];refs=doc['labels'];v='地面实验室'if env=='地面'else'轨道微重力'
    s=heading(v+'的逐例记录','同一行的两款模型使用相同的来料、环境与测量设置。瞬时列给出最高合力和指号，100 ms 列给出任一指的时间平均峰值，单位均为 N。')
    rows=[]
    for n,t in refs.items():
        if t['env']!=env:continue
        inp=t['input'].split('_')
        key=inp[0]+' '+({'edge':'边界','uniform':'均匀','local':'局部'}[inp[1]]if len(inp)==2 else '长弧')
        title='L'+n+'　'+key+' · '+('原'if t['precision']=='原条件'else '宽')
        rows.append([title,*cell(vals.get('C_L'+n)),*cell(vals.get('TE_L'+n))])
    assert len(rows)==16
    s+=table(['工况与精度','J599','瞬时 / 指号','100 ms','TE','瞬时 / 指号','100 ms'],rows,'number matrix')
    s+='<p class="note">原为原精度，宽为放宽精度。2042 的边界和局部是两种来料。棕色为单指瞬时合力高于 30 N。两列的最大值不一定出自同一根手指。</p>'
    s+='<h3>按实际停止位置归类</h3>'
    rows=[]
    for k,name in [('C','J599 满针'),('TE','TE 满针')]:
        z=[x for x in vals.values()if x['model']==k and x['env']==env]
        rows.append([name,str(len(z)),str(sum(r['pass_all']for r in z)),
              '、'.join(grade(a)+' '+str(b)for a,b in sorted(Counter(r['outcome']for r in z).items()))or '待核验'])
    s+=table(['型号','已核验','通过','各终态次数'],rows,'compact')
    s+=panel('每次原判都保留。提早停下的工况没有经历后续旋进和撤手，较低的载荷峰也可能出现在较短的运动里。比较算法时，应在相同来料和相同装配终点下再看力峰。')
    return s
def mount_diagram():
    # Schema only; no restricted CAD vertices in the report.
    u='<rect width="648" height="156" fill="#f6f8f6" rx="5"/>'
    def rect(x,y,w,h,color):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>'
    u+=line(21,85,622,85,'#92a9ab',1)
    u+=rect(28,55,98,60,'#315260')+rect(126,49,26,72,'#234452')
    u+=rect(152,36,78,98,'#93a8ad')+rect(230,24,22,122,'#556f79')
    u+=rect(252,35,22,100,'#02736a')
    u+='<path d="M274 35H310L321 57H286V113H321L310 135H274Z" fill="#02736a"/>'
    u+='<path d="M309 35L322 57H286V113H322L309 135H382V35Z" fill="#789698"/>'
    u+=rect(382,43,129,84,'#315260')
    u+=rect(511,40,31,90,'#758f95')+line(542,50,613,34,'#536d73',9)+line(542,118,613,135,'#536d73',9)
    u+=line(152,31,152,139,'#b55a2c',2.5)
    for x,t in [(81,'第七轴'),(189,'腕侧壳体'),(289,'配合段'),(443,'三指手基座')]:
        u+=txt(x,17,t,'middle')
    u+=txt(152,150,'法兰面','middle','#9a461c')+txt(466,148,'轮廓示意，非加工图','middle')
    return fig(u,156,'橙线为机械臂末端安装面。绿色表示按实手三处凸耳推定的配合段。')
def wrist_section(rows,box):
    info=read(E/'腕部安装.json');contact=read(E/'腕部贴合.json')
    clips=[read(E/'手臂安装'/f'{q}.json')for q in rows]
    sights=[read(E/'腕座视场'/f'{q}.json')for q in rows]
    spans=[read(E/'腕座净空'/f'{q}.json')for q in rows]
    frames=sum(x['frames']for x in clips);shots=sum(len(x['exposures'])for x in sights)
    uncertain=sum(x['unresolved_exposures']for x in sights)
    w=heading('机械臂和实手怎样装在一起','实手参考点固定在第七轴坐标的 +Z 45 mm 处。三个模型文件的父子关系一致，腕座两端没有相对自由度。')
    w+=mount_diagram()
    w+='<h3>修复腕部断口</h3><p>第七轴网格止于法兰面，替换手部表面后最近的手侧点距该面 '+f(info['original_gap_mm'],3)+' mm。此前的回放漏了机器人侧安装外形。现从原总装恢复壳体和安装盘，按实体三指手的快换端面配准，保留手掌、抓握点、相机标定和运动轨迹。</p>'
    w+=table(['检查对象','核对方法','结果'],[
       ['机械臂侧','末端安装面共面投影',f(contact['arm_face_shared_mm2'],1)+' mm²'],
       ['手侧三处','名义贴合、压入和拉开 1 μm','三处均能区分'],
       ['浏览器姿态','逐帧反解两个坐标系',f'{frames:,} 帧'],
       ['相机图像','按原成像范围检查腕部遮挡',f'{shots:,} 次曝光，{uncertain} 次待细查'],
       ['运动边界','手指、其他臂节、工位、线束与插头',f'{len(spans)} 条轨迹']],'compact zebra')
    w+='<p class="note">固定连接由运动学保证。贴合面积仅衡量三角面覆盖，不能代表螺栓预紧或受压面积。早停时线束信号以最后可得的时刻为界。</p>'
    w+='<h3>线束的两类接近状态</h3>'
    w+='<p>以止推修正前的轨道 C L11 为例，原综合余量下界为 −0.133 mm。逐步细化线束与手部运动界后，对这根手指可证明至少还有 0.150 mm。C L12 则有实际线缆接触，手线合力峰约 0.039 N。两条原判均保留，第二次检查不改分。</p>'
    w+=panel('腕部新增外形参加独立净空和光学检查。现有三指手惯量仍来自 L 的安装模型。缺少机器人侧实物图纸和称量，没有另设一组质量、碰撞刚度或传感器补偿。',True)
    sheet('刚性安装与独立检查　/　保留 L 控制和标定','腕部与线束',w,box)

def bearing_chart(data):
    svg=''
    for i,(name,group)in enumerate(data):
        x=55+310*i;width=257
        svg+=txt(x,17,name,'start','#27454e',13)
        for peak in [0,4,8,12]:
            y=159-peak*10;svg+=line(x,y,x+width,y)+txt(x-7,y+4,str(peak),'end')
        for which,p in enumerate(group):
            with p.open(encoding='utf-8-sig')as fp:d=list(csv.DictReader(fp))
            n=max(int(t['step_local'])for t in d)+1
            end=(max(int(r['step_local'])for r in d)+1)/7680.
            points=[(x+float(j['step_local'])/n*width,159-10*float(j['error_N']))for j in d]
            curve=' '.join(f'{a:.2f},{b:.2f}'for a,b in points)
            color='#007365'if which else'#a64d1f'
            svg+=f'<polyline points="{curve}" fill="none" stroke="{color}" stroke-width="1.4"/>'
            if not which:
                px,py=min(points,key=lambda p:p[1]);svg+=dot(px,py,color)
                svg+=txt(px-3,max(27,py-7),f((159-py)/10),'end',color)
        svg+=txt(x,178,'动作开始')+txt(x+width,178,'动作结束','end')
    return fig(svg,187,'止推反力误差和，单位 N。橙线为原求解，绿线为修正后。按各自动作进度横向对齐。采用每 32 步采样和原始峰值点，完整时序见交互页。')
def bearing_section(data,box):
    w=heading('螺纹推动螺套，螺套推动本体','螺套可在插头本体上沿轴向移动。内部止推面先承力，外壳的金属止口可能仍未接触。两者在输出中分别记录。')
    rows=[];plots=[]
    for k,l in [('C_L05_13_13','J599 C · 地面 L05'),('TE_L09_58_61','TE · 地面 L09')]:
        ps=[P/'同窗止推'/(k+'_original.json'),E/'同窗止推'/(k+'_corrected.json')]
        plots.append((l,[p.with_suffix('.csv')for p in ps]))
        for j,p in enumerate(ps):
            q=read(p);limit=q['peak_abs_pressure_error_N']
            rows.append([l.split(' · ')[0]+(' 修正'if j else' 原始'),f"{q['steps']:,}",f"{q['steps_open_at_1e_7_mm']:,}",f(limit,3)if limit>.001 else f'{limit:.2e}',f(q['f123_N'][1]),f(q['last_mm'],4)])
    w+=bearing_chart(plots)
    w+=table(['局部动作','积分步数','开隙带压步','误差峰值 N','F2 峰 N','末深 mm'],rows,'compact number zebra')
    w+='<p class="note">L05 取动作 13，L09 取动作 58 至 61。以原状态开始，再按当前反馈独立运动。原接触重放分别有 33,083、31,423 步的状态和控制流与原试验逐字节一致。TE 结束时间相差一个控制周期。</p>'
    w+='<h3>为什么止推面会额外承力</h3><p>原先的摩擦锥会将部分切向滑移耦合进法向压力。用实际步末轴向位移计算应有压缩量，再与求解反力逐点对照。修正后使用与金属工作牙相同的滑动修正，并在闭合首步根据解出的法向力限制切向力。</p>'
    b=[read(E/'全程止推'/f"{k}.json")for k in data]
    if b:
        n=sum(x['records']for x in b);bad=sum(x['clear_gap_steps']for x in b);peak=max(x['pressure_high_N']for x in b)
        w+=panel(f'修正后整机共检查 {n:,} 个物理步。开隙带压 {bad:,} 步，四点压力误差和峰值 {peak:.4g} N。此处计入已经核验的全部取件、入键、旋进和保持阶段。',bool(bad))
    w+='<p class="note">开隙带压的数值带为步末间隙大于 10⁻⁷ mm 且接触力大于 10⁻⁵ N。该容差只用于记录。压力误差衡量方程一致性，不等于实物力的测量误差。</p>'
    sheet('同一起点的局部复算　/　不改整程原判','内部止推与接触求解',w,box)

def verdict_section(data,control,box):
    w=heading('腕部有回矩，外壳是否抵肩','L 控制器在正向短脉冲后测制动力矩与轴向力。二者的比值有长度量纲。它可以大于螺套半径，不能解释为本体进给。')
    rows=[];balances=[]
    for k in ['C_L01','TE_L09']:
        if not any(u['tag']==k for u in data):continue
        q=next(u for u in data if u['tag']==k)
        vote=[x for x in read(E/'许可路径'/f'{k}.json')['windows']if x['approved']][-1]
        a=[v for v in read(E/'制动位姿'/f'{k}.json')['records']if v['approved']][-1]
        state=q['equilibrium'];loads=state['reactions']
        path='回矩和做功'if vote['work_branch']and vote['lever_branch']else ('回矩' if vote['lever_branch']else'做功')
        rows.append([k,path,f(vote['braked_N'],3),f(vote['braked_Nm'],4),f(a['encoder_tightening_deg'],1),f(a['ring_net_tightening_deg'],4),f(state['gap'],4)])
        balances.append([k,*[f(loads[x],3)for x in ['thread','seal','clip','band','stop']],f(loads['applied_barrel'],3)])
    w+='<h3>修正后两款件的放行证据</h3>'
    if rows:
        w+=table(['编号','末端支路','轴力 N','矩 N·m','腕角 °','螺套 °','余隙 mm'],rows,'compact number zebra')
        w+='<p class="note">腕角和螺套相对本体的净旋紧角取同一试探到制动窗口。余隙为撤手后 3 秒末帧计入倾斜的金属止口间隙。</p>'
        w+='<h3>末帧的轴向力，座口向外为正</h3>'
        w+=table(['编号','工作牙','孔周密封','夹簧','接地簧','金属止口','线束'],balances,'compact number zebra')
        w+='<p class="note">单位 N。另计自重后，这两次地面记录的末帧力与力矩均平衡。整件受力相加时，内部止推和防松反力抵消。独立测得的空手状态不能证明金属贴合。</p>'
    else:w+=panel('等待已撤手工况的原始波形。')
    w+='<h3>把回矩分解到同一根螺套转轴</h3>'
    u=[]
    for k in ['C_L01','TE_L09']:
        x=read(P/'回矩分解'/f'{k}.json');v=x['brake'];a=v['torque_Nm'];assert v['count']==737
        u.append([k,*[f(a[h],4)for h in ['fingers','thread','thrust','lock','stop']]])
    w+=table(['修正前','三指','工作牙','内部止推','止退','外壳止口'],u,'compact number zebra')
    w+='<p class="note">单位 N·m，旋紧为正。选取制动窗首末报文之间的 737 个积分步。两例重放与记录的物理流完全一致。腕部报文另有传感与滤波延迟，不能和表中力矩逐项等同。</p>'
    n=len(data);permits=[x for x in data if x.get('release')and x['release']['accepts']]
    early=sum(bool(x['release']['missed'])for x in permits)
    w+=panel(f'修正后已有 {n} 次满针整程核验。其中 {len(permits)} 次实际进入撤手保持且有批准记录，{early} 次批准并撤手却全程无止口承载。',early>0)
    w+='<h3>原控制器继承了哪些假设</h3><p>控制端继续使用旧 M2 的 7.580 mm 回矩参考和 3.75° 探测脉冲。新件的螺纹摩擦、止推和止退面均已变化。旧 M2 通过记录中，17 例仅走回矩支路，3 例仅走做功支路，12 例两路均通过。若强制两路同时满足，20 例真通过会被拦截，仍会放过修正后的 J599 L01。</p>'
    sheet('制动查验与金属止口　/　原始传感器信号独立复算','放行与实际承载',w,box)
def material_section(box):
    w=heading('密封刚度怎样影响插深和指力','以下是修正前 TE 地面 L01 的材料敏感性试验。按原动力学从密封尚未受力的动作 88 开始，在动作 119 之前停止。')
    rows=[]
    for key in ('软','标称','硬'):
        q=P/'材料复核'/f'TE_L01_{key}_88_118.json'
        band=q.parent/'载荷'/q.name
        if not band.exists():continue
        s=read(q);d=read(band);v=next(x for x in d['crossings']if x['target_mm']==14.4)['first_observation']
        rows.append([f(d['G_MPa']['G_lip'],1),f(v['seal_N']if v else None),f(s['max_depth_mm'],4),f(s['max_seal_N']),f(d['peak_envelope_N'][0]),f(d['peak_envelope_N'][3]),f(s['max_stop_N'])])
    w+=table(['G MPa','14.4 mm 时 N','最深 mm','密封峰 N','指峰 N','100 ms N','止口 N'],rows,'number compact zebra')
    w+='<p class="note">G 为同时用于两处密封的剪切模量。14.4 mm 列取首次进入该深度的物理步。指峰和 100 ms 列从三个手指各自的峰值中取最大值。密封力是内部接触法向和。</p>'
    w+='<h3>三条轴向基准</h3>'
    w+=table(['事件','本体参考深度','判读依据'],[
      ['孔周凸台接近倒角','14.0331 mm','各孔由位置和倾角单独计算压缩。'],
      ['周边密封初触','14.6050 mm','独立计算周边各处，考虑偏心与倾角。'],
      ['金属止口抵肩','15.0114 mm','壳体接触并有实际反力。']],'compact zebra')
    w+='<p>软胶在相同插深时阻力较低，闭环中却多进入约 0.368 mm。更深的压缩使密封峰和指端峰都可能升高。标称材料分支在 348,544 个物理步及相应的传感与决策周期上复现了原始记录。材料变化前的共同前段为 20,595 步。</p>'
    w+='<h3>照片和手感约束不了的参数</h3><p>没有测得两款件的动态摩擦系数、胶料模量、螺母轴向游隙、止退预紧和绝对角相位。公开手册可以核对接口尺寸和机构类别。使用其中一组材料参数产生的阻力不能直接当作实物的扭矩标定。</p>'
    w+=panel('针孔承载、密封压缩、遮住红带以及金属止口受力分别跟踪。实物样件不带针，不能用满插 128 对的阻力解释其旋松手感。',True)
    sheet('闭环材料敏感性　/　不调整实物参数以换取成功','密封阻力和装配行程',w,box)

def make(final=False):
    doc=read(E/'统计.json');rows=doc['data'];allv=list(rows.values())
    control=read(P/'统计.json');historical=control['data']
    assert doc['corrected_bearing']and not control['corrected_bearing']
    table_main=[x for x in allv if x['model']in ('C','TE')];n=len(table_main)
    assert all(x['pass_all']==(x['outcome']=='SEATED_AND_LOADED')for x in allv)
    if final:assert n==64
    s3=root/'J599-S3';te=root/'TE-D38999-J35-M3'
    proofs=read(E/'环境比对.json')
    assert all(x['modelsha']==proofs['models'][x['model']]['model_sha']for x in allv)
    aux=[x for x in allv if x['model']in ('A','B')]
    with (V/'原件索引.csv').open(encoding='utf-8-sig')as h:src=list(csv.reader(h))[1:]
    assert len(src)==12
    def cite(i,title):return link(title,src[i-1][6])
    cover='全量记录' if n==64 else '阶段记录'
    box=[]
    summary=doc['totals']
    def count(m):return str(summary[m]['passed'])+' / '+str(summary[m]['completed'])if summary[m]['completed'] else '待核验'
    complete=sum(x['pass_all']for x in table_main)
    w=heading('J599 与 TE D38999 装配核验','L 版差压复证　/　修正螺套止推接触后的整机试验。保留实手传动、机械臂、动态线束、地面实验室和 400 km 轨道工位。按每条原始记录判定。',True)
    w+=stats((str(n)+' / 64','已核验满针工况'),(count('C'),'J599 通过 / 已核验'),(count('TE'),'TE 通过 / 已核验'))
    w+=pair(image('S3_profile','J599 · S3.0　对接侧视'),image('M3_separated','TE · M3.1　插头和方盘插座'))
    if n<64:w+=panel('<strong>阶段报告</strong>　尚有 '+str(64-n)+' 个满针工况未完成核验。已结束的记录可能集中在早停情形，不能据此推算最终通过率。',True)
    else:w+=panel(f'<strong>整程原判</strong>　两款满针模型共 {complete} 次通过，{n-complete} 次未通过。无针机械对照另列。原 M2 的记录只用于对齐输入。')
    w+='<h3>模型现在能回答哪些问题</h3><p>可用来比较相同输入下的抓取、寻键、换抓、旋进和撤手行为。逐次检查真实模拟接触、止口反力与保持。原始整程、独立零件检具和数值敏感性试验分别统计。</p>'
    w+='<h3>哪些结论还需要实物</h3><p>手持 J599 的卡顿次数与方向用于约束防松面。TE 的内部机构来自独立的专利候选。两款都没有这一批实物的拆检和转矩标定。手指合力的瞬时峰对步长敏感，不能据此签发实机限力或载荷合格结论。</p>'
    w+='<h3>本次核验的两处关键修正</h3><p>先修正止推面相对滑动产生的额外法向压力，再从托盘重新运行。独立核对腕部固定关系、补回转接外形。历史工况与修正后结果分开，各自保留当时的原始判定。</p>'
    w+='<p class="note">02–03 总装与手感　04–05 工位与腕座　06–07 整程　08–09 止推与放行　10–12 力学对照　13 保持　14 依据</p>'
    sheet('适用范围与结果　/　'+cover,'25-35 N　/　128 孔位',w,box)
    w=heading('哪些尺寸有实物依据','照片可识别 J599/26FJ35PN 插头和 J599/20FJ35SN 方盘插座。插头尚未装针，照片无法确认插座孔内是否有金属套管，因此两种状态均保留。')
    w+=table(['版本','装配状态','实体数','插头总成 g','插座 g'],[
        ['J599 A','插头无针、插座空孔','441','52.135','55.174'],
        ['J599 B','无针、装 128 组金属插孔','953','52.135','77.745'],
        ['J599 C','128 对接触件装齐','1,081','61.409','77.745'],
        ['TE M3.1','独立壳体、128 对装齐','1,082','60.969','78.450']],'number zebra')
    w+='<p class="note">质量按实体体积和材料密度估算，不含随动线束。A 和 B 只改变固定插座内的金属件，所以手上拿起的插头一样重。实体数来自四套独立 STEP 总装。</p>'
    w+='<h3>关键尺寸与证据边界</h3>'
    w+=table(['项目','J599','TE','依据或限制'],[
       ['抓握外径','47.50','47.3456','J599 依据外形图和照片。TE 读取原图模。'],
       ['宽槽或平面宽','6.28','6.35','照片估计与原图模。细纹深度未量。'],
       ['法兰宽 × 厚','46 × 3.09','46.0248 × 3.048','四个斜向长孔分别建模。'],
       ['工作螺纹','三头右旋','三头右旋','螺距 2.54，导程 7.62。切入相位待测。'],
       ['后附件螺纹','M37×1','M37×1','单头，随插头本体运动。'],
       ['轴向游隙','1.00','1.00','模型参考量，未用样件量测。'],
       ['周边密封初触','14.605','14.605','几何参考面。受压缩、倾角和偏心影响。'],
       ['金属止口','15.0114','15.0114','与密封面分开，检查实际承载。']],'compact zebra')
    w+='<p class="note">长度单位为毫米。小数位反映模型输入的精度，不代表实物制造公差。相机用毫米，线束内部力学用国际单位制，两者按安装坐标变换。</p>'
    w+='<h3>交叉检查</h3><p>按 '+cite(3,'MIL-STD-1560C 的 25-35 排列')+'建立每端 128 个 22D 孔位。逐一核对两端镜像和 32 根导线落点。J599 两张侧照的抓握区外径投影中位偏差为 −0.11% 和 +0.50%。这些照片也参与过拟合。</p>'
    w+=panel('外形、孔位和配合面可以复查。外露附件齿与内部防松机构分开建模。实体外形和插合状态都不足以判定针孔接触电阻。')
    sheet('四套总装　/　长度单位 mm','几何与惯量',w,box)
    cfgs={v:read(s3/f'验证/旋松/resolution/{v}_S3_512000.json')for v in 'ABC'}
    w=heading('旋松约一圈，为什么能感觉到三次卡顿','使用者的描述针对已对接、插头无针的样件。旋紧基本顺滑，旋松到脱开只有三次明显阻力，间隔大致均匀。该描述只约束 A 和 B。')
    w+=blocks(cfgs)
    w+='<h3>手持条件的同轴对照</h3>'
    data=[]
    for v,d in cfgs.items():
        a=d['loosen'];turns=[x for x in a['events']if x['kind']=='行程中']
        assert len(turns)==a['n'] and d['cycle_ok']
        data.append([v,str(d['tighten']['n'])+' / '+str(a['n']),f(d['contact_to_clear_deg'],1)+'°',
            f(d['angle_to_exit_deg'],1)+'°','　'.join(f(i['duration_ms'],2)for i in turns)])
    w+=table(['版本','旋紧 / 旋松','到脱牙','到分离','各次近停时长 ms'],data,'number zebra')
    w+='<p class="note">独立手持检具采用 512 kHz、1.55 rad/s 的驱动和有限刚度手柄。转速低于驱动的 5% 且持续至少 10 ms 记为近停。起动、末段、脱牙后的事件单列。模型相位零点由试算定义，绝对角度未经实测。</p>'
    cycle=[]
    for v in ('A','B','C','TE'):
        p=E/'装配台架'/(v+'_free_7680.json')
        if final:assert p.is_file()
        if p.exists():
            a=read(p)
            assert a['source_nq']==30 and a['source_sha']==proofs['models'][v]['model_sha']
            y=read(E/'阻力复核'/p.name)['bound']
            full=E/'分离复核'/p.name
            text='待复核'if not full.exists()else ('已分离'if read(full)['fully_separated']else'未证实')
            angle=f(y['last_loaded_angle_deg'],2)+' / '+f(y['projected']['disjoint_through_end_deg'],2)
            cycle.append([v,a['tighten']['in_travel'],a['loosen']['n'],angle,text])
        else:cycle.append([v,'待核验','待核验','—','—'])
    w+='<h3>从 L 装配副本取出的独立连接器</h3>'
    w+=table(['版本','旋紧途中','旋松途中','末次承载 / 确认脱牙 °','整圈退出'],cycle,'number compact')
    w+='<p class="note">第二组保留本体六个自由度和螺套游隙，按 7,680 Hz 计算，未接入三指和线束。计入偏心与倾角后给出保守脱牙界限。末次承载可早于脱牙。</p>'
    w+=panel('J599 三处阻力来自样件反馈。若只把持续时间改为 15 ms，A、B 旋松近停都从 3 次变成 2 次。改变速度和阻尼后，每种配置在 21 组独立同轴输入中有 10 组符合原先的方向和次数。不能由三次卡顿推断物件内部只有三个齿。',True)
    sheet('手持反馈与独立检具　/　各次角度为模拟值','手持与整程分开核验',w,box)

    channels=read(E/'出线核对.json')
    assert len(channels['checked'])==4 and all(r['wired_geometry']==32 and r['link_error_mm']<1.e-6 for r in channels['checked'])
    w=heading('把两套连接器放回同一套 L 工程','运行入口调用原 L 工程的单次装配程序。三指从托盘取件。视觉估计中心和轴线，周向键位靠接触探测。真实模拟位姿只用于事后检查。')
    w+=stats(('111','实手碰撞几何块'),('32 芯','线束直径 7 mm'),('33 节点','线束总长 550 mm'))
    w+=table(['项目','保持原样的部分','连接器变化引起的调整'],[
        ['控制','差压复证、额定设置、原判和采样时序','逐项核对原登记的 142 项源码与数据。'],
        ['手与臂','四杆机构、传动、全桥、相机及腕力输入','保留原来的 21 组机械臂和手部网格。'],
        ['连接器','使用同一工位和夹具','更换本体、螺套、屏蔽簧及方盘插座四组。'],
        ['动态线束','弯扭、本体带动、末端支承、惯性和手线接触','力臂随样式更新。J599 为 30.95 mm，TE 为 31.00 mm。'],
        ['地面','1 g 实验室、工作台和理线支承','重力作用于新模型质量和惯量。'],
        ['轨道','400 km 随行系、引力差、科氏项及基座扰动','空间站外观用于展示工位。没有实轨测试。']],'compact zebra')
    w+='<h3>J599 的端面和侧壁为什么要重新定位</h3><p>J599 固定压盖会进入旧侧壁采样区。将区间从 22.70–26.30 mm 移到可见的 24.46–28.26 mm。封线面比附件齿顶低 0.64 mm，相应修正双平面偏置。相机、噪声、算法与试提门槛不变。TE 保留原读数窗口。</p>'
    candidates=[a for a in table_main if a['model']=='C'and a.get('optics')and a['optics']['old'] is not None]
    if candidates:
        before=[a['optics']['old']for a in candidates];after=[a['optics']['error']for a in candidates]
        text=f'满针 J599 有 {len(candidates)} 条可复核的悬停记录。同一组六帧影像上，横向误差中位数从 {f(statistics.median(before),3)} mm 变为 {f(statistics.median(after),3)} mm。这是仿真位姿对照。'
    else:text='在四组未参与选取窗口的影像上，横向误差由 1.155–1.463 mm 降到 0.069–0.153 mm。校准来自图模几何。'
    w+=panel(text)
    w+='<h3>线束怎样核对</h3>'
    hw=sum(a['handwire']for a in allv)
    w+=f'<p>四个模型的 32 个出线位置全部落在对应孔心。按原始 240 Hz 记录核对出线安装点和每段长度，共 {sum(a["wire_frames"]for a in allv):,} 帧，手线几何交叠记录 {hw:,} 帧。另从浏览器数据反解全部 33 个节点，显示坐标采用 0.05 mm 量化。回放降至 24 Hz，力峰仍从每个物理步取值。</p>'
    w+='<p class="note">前段积分 1,920 Hz，旋进与保持 7,680 Hz。指根全桥 1 kHz，数字决策 240 Hz。F2 为掌面方位固定的手指。相机没有获得插头周向键位真值。</p>'
    if historical.get('TE_L24',{}).get('approach'):
        z=historical['TE_L24']['approach']
        assert z['lp']==z['clear']==z['open']==21 and .083<z['longest_s']<.084
        w+='<h3>为什么找到几何通道仍可能中止</h3><p>修正前轨道 TE L24 有连续 21 个采样姿态通过事后的固定方向直推检具，首尾相隔 83 ms，导柱和键的保守余量下界约 1.3–6.8 μm。实际该段仅插入约 0.465 mm。控制器最终到达搜索边界，未完成入键。</p>'
    sheet('同组输入　/　机械与传感','地面和轨道设置',w,box)
    wrist_section(rows,box)
    for env in ['地面','轨道']:
        w=byenv(doc,env)
        w+='<p class="note">原精度的腕力白噪声为 0.10 N，深度噪声为 0.15 mm。放宽精度对应 0.20 N 与 0.35 mm。相机外参与镜头误差按原档案一并变化。</p>'
        sheet('逐例原判　/　128 对机械接触件','地面 1 g'if env=='地面'else'轨道 400 km',w,box)
    bearing_section(rows,box)
    verdict_section(table_main,control,box)
    w=heading('起牙处受阻，先把螺纹和针组分开','止推修正前的地面 L05 的 TE 满针试验在后续保护动作中停止。两次正旋期间，记录到的承载针孔对数都为零。此时查螺纹、导向、螺套游隙和抓持，比先调针组摩擦更有针对性。')
    run=read(P/'起牙/TE_L05.json');s=historical['TE_L05']
    assert all(not r['maximum_pins']for r in run['actions'])
    w+=table(['动作','螺套实际转角','本体进给 mm','牙面法向和峰 N','最大承载对数'],
        [[a['action'],f(a['spin_deg'])+'°',f(a['body_feed_mm'],3),f(a['N']),a['maximum_pins']]for a in run['actions']],'number')
    d=s['angles'][-1];assert d['action']==28
    w+='<h3>固定第二次正旋中牙面载荷最大的姿态</h3>'
    w+=f'<p>在模拟第 {f(d["s"],3)} 秒，螺套原点偏心 {f(d["offset"],3)} mm，轴线倾斜 {f(d["tilt"],3)}°。保持相同轴向位置，分别取消偏心或倾角。只在离线几何检具中转动内螺纹相位，不给控制器注入角度。</p>'
    forname=['记录姿态','只消除偏心','只校正倾角','完全同轴']
    aa=[]
    for i,v in enumerate(forname):
        c=d['counts'][i]
        a='未采到'if c==0 else f(d['widths'][i],3)+'°'
        b='未采到'if d['delta'][i]is None else f(d['delta'][i],3)+'°'
        aa.append([v,str(c)+' / 960',b,a])
    w+=table(['几何条件','无交叠样本','0.50° 牙面网格','0.25° 牙面网格'],aa,'number zebra')
    w+='<p class="note">每隔 0.125° 取样一次，覆盖一个 120° 对称周期。对相交状态变化处二分细化后，合计可分离的角度宽度。未采到仍可能存在更窄的区间。两列为不同的牙面离散精度。</p>'
    w+=panel(f'<strong>同轴时约 {f(d["widths"][3])}°，记录姿态约 {f(d["widths"][0])}°。</strong> 这说明偏心和倾角会共同改变可用角度。该静态角宽没有包含运动、弹性和摩擦，不能解读为装配成功率，也不能直接生成旋转指令。')
    w+='<h3>用连续截面再算一次</h3>'
    dev=max(z for v in run['points']for x in v['analytic']['discretization_difference_um']for z in x.values()if z is not None)
    w+=f'<p>将螺旋面展开，在同轴条件下求有限牙首尾和牙侧的禁入区间。两个峰值姿态上，沿轴向的交叠边界与两档独立三角面检查相差最多 {f(dev,3)} μm。此差值属于同一图模的数值验证，不能当作实物尺寸公差。</p>'
    w+='<p class="note">本体插深 6 mm 是途经点，7.85 mm 是名义交接位置。实际承力会因预置角、倾角和螺套游隙前后变化。首次承力由逐步牙面反力确定。</p>'
    if 'TE_L01'in historical:
        w+='<h3>另一种中止发生在密封受压之后</h3>'
        w+='<p>地面 L01 的 TE 满针件最深到 14.585 mm。孔周凸台的法向和约 87.76 N，外围密封间隙下界约 0.0189 mm，止口反力为零。该力是连接器内部 128 个孔周位置的模拟反力，不能当成手指力。密封分区参照 '+cite(4,'系列 III 规范 §3.4.3.4')+'。</p>'
    sheet('逐次起牙相位　/　固定姿态诊断','修正前对照　·　TE M3.1',w,box)
    a=rows['C_L01']['refine']
    assert a['digit']==1 and a['series'][-1][0]==64
    w=heading('一步内最高的指力可靠吗','截取同一段约 120 毫秒的原始动作，保持电机目标和支承系数，改变积分步长。运动、接触和线束都重新求解。这组数值诊断不改变整程原判。')
    w+=pressure_plot(a['series'])
    tab=[]
    for label,tag in [('J599 · L01','C_L01'),('TE · L09','TE_L09')]:
        if tag not in rows or not rows[tag]['refine']:continue
        arr=rows[tag]['refine']
        for row in (arr['series'][0],arr['series'][-1]):
            tab.append([label+' F'+str(arr['digit']),str(row[0])+'×',*[f(x)for x in row[1:5]],f(row[5],3)])
    w+=table(['局部试验','频率','瞬时 N','1 ms N','10 ms N','100 ms N','力模积分 N·s'],tab,'number compact zebra')
    step=read(E/'峰值相位'/'C_L01.json')['rows']
    w+=panel(f'4 倍时峰值比原峰晚 {step[2]["delta_ms"]:.2f} ms。8 倍时最大值距窗口起点仅 {step[3]["left_ms"]:.2f} ms。64 倍时回到原峰时段取同宽平均为 {step[-1]["at_ref_bin_N"]:.2f} N。各档最大值可能来自不同碰撞。',True)
    w+='<h3>可以判断什么</h3>'
    w+='<p>这次 J599 的 4 倍与 64 倍局部 100 ms 均值峰相差约 0.03 N，瞬时最高值相差约 47 N。仅凭三指桥和腕力计无法还原微秒级接触峰。实物峰值还取决于指垫、指根刚度、载荷传感器带宽与安装方式。</p>'
    w+='<p class="note">同指各接触力先做矢量和再求模。法向和是标量之和。窗口内的力模积分与矢量冲量不同。局部时间窗和整程的最高值也应分开。</p>'
    sheet('同指令数值诊断　/　局部窗口不回填整程','接触力与数值误差',w,box)
    material_section(box)
    w=heading('整程是否真的完成','保留 L 的原判。末段核对机器人是否已张开并撤离，牙面和止口是否持续承载、密封有无失压、有效承载针孔对数是否保持 128。达到某个插深本身不能通过。')
    tab=[]
    for k,name in [('C','J599 满针'),('TE','TE 满针')]:
        z=[q for q in table_main if q['model']==k]
        tab.append([name,len(z),sum(bool(q['joint'])for q in z),sum(bool(q['seat'])for q in z),
          sum(q['withdraw']is True for q in z),sum(q['pass_all']for q in z),sum(bool(q['extension']and q['extension']['combined']and q['pass_all'])for q in z)])
    w+=table(['型号','已核验','交接后记录','曾抵肩','已撤手','原判通过','通过且保持 60 s'],tab,'number compact')
    w+='<p class="note">交接后记录指已经进入后段且有完整的螺纹物理流。原判末窗为 3 秒，即 23,040 步。未到末窗的状态不做撤手后保持试验。</p>'
    extra=[a for a in table_main if a['extension']];replays=[a['observer']for a in allv if a['observer']]
    reached=[x for x in table_main if x['sustain'] is not None]
    if reached:
        pending=len(reached)-len(extra)
        message=f'{len(reached)} 次满针记录达到原 3 秒末窗。'
        if extra:message+=f'其中 {len(extra)} 次逐步复现原末窗后又观察了 57 秒，每次统计 460,800 步。'
        if extra:
            message+=f'全程接触持续承载 {sum(x["extension"]["full"]for x in extra)} 次，延长段控制正常 {sum(x["extension"]["control_ok"]for x in extra)} 次。末列要求两项同时满足。'
        if pending:message+=f'另有 {pending} 次尚在复核延长记录。'
        n_false=sum(bool(x.get('release') and x['release']['missed'])for x in table_main)
        if n_false:message+=f'有 {n_false} 次程序许可撤手却始终未抵肩，仍保留未完成的判定。'
        w+=panel(message,bool(n_false))
    else:
        w+=panel('当前已核验的满针工况没有进入末窗。没有可用于判定撤手后 60 秒保持的实际记录。原 M2 的通过记录不能替代。',True)
    w+='<h3>无针插头，带等效线束负载</h3>'
    if aux:
        w+=table(['配置','环境','工况','终态','瞬时最高 N','100 ms 最高 N'],
              [[q['model'],q['env'],'L'+q['number'],grade(q['outcome']),f(max(q['force'][0])),f(max(q['force'][3]))]for q in aux],'number compact zebra')
    else:w+='<p>无针机械试验单独登记。当前还没有已核验的带线记录。</p>'
    w+='<p class="note">A、B 均无插针，分别代表插座空孔和装有金属插孔。带线仅用于相同机械负载下考察操作。原控制器的 128 对要求保持不变，无针试验不并入满针统计。</p>'
    w+='<h3>保护动作与传感复算</h3>'
    w+=f'<p>已对 {len(replays)} 条后段记录、{sum(z["ticks"]for z in replays):,} 个数字控制周期做独立重放。43 项输入和 35 项输出逐值一致。记录中共有 {sum(z["alarms"]for z in replays):,} 次报警。仿真全桥到达上限码时，不可按线性换算继续外推。</p>'
    w+='<h3>怎样判断接触可信度</h3>'
    checks=sum(a['FCL']or 0 for a in allv);mismatches=sum(a['mismatch']or 0 for a in allv)
    w+=f'<p>对触发深交叠精查的工作牙，独立三角面碰撞复查 {checks:,} 次，边界符号不一致 {mismatches:,} 次。记录的正间隙受压共 {sum(x["open_steps"]or 0 for x in allv):,} 步。检查对象是计算表面与数值方程，实物刚度和摩擦仍待实测。</p>'
    sheet('满针与无针对照分列　/　末窗单独复核','撤手、保持和保护',w,box)
    w=heading('依据与可复现范围','以下资料支持不同层面的判断。按图纸建模、按照片估算、按手感约束、采用系列候选和实际测试是不同的证据。完整页码、出处和原文件摘要收录在资料索引。')
    w+=table(['公开文献及图纸','本项目怎样使用'],[
      [cite(1,'郑州航天电子 J599 手册'),'第 9–11、23、25、29 页。核对料号、壳号、三头螺纹、五键、红带及包络。不能确认照片中实物的制造厂。'],
      [cite(2,'TE DTS26F25-35PN'),'插头型谱与接触件配置。抓握外形另由原项目的 TE 图模读回。'],
      [cite(3,'MIL-STD-1560C 图 9'),'第 154–156 页。25-35 排列、孔位和编号。'],
      [cite(4,'MIL-DTL-38999N 修订 2')+' · '+cite(5,'/20H')+' · '+cite(6,'/26G'),'系列 III 的互配、螺纹、外形和安装界面。作为 J599 兼容基准，不能替代该厂的制造尺寸。'],
      [cite(7,'M39029/56')+' · '+cite(8,'M39029/58'),'22D 插孔、插针外廓参照。实际接触夹紧力没有从外径直接推定。'],
      [cite(9,'贵州航天电器系列图册')+' · '+link('系列说明转载','https://www.renrendoc.com/paper/193996873.html'),'系列说明第 2.1 节支持动静棘轮与波形垫圈方案。样件内部未拆检。'],
      [cite(10,'CN116243430A')+' · '+cite(11,'CN106199848A'),'可比机构与不同齿坡的方向作用。光纤型示意图的齿数未直接移植到本样件。'],
      [cite(12,'DEUTSCH US10938152B2'),'图 1–6 支持双排错齿与弹片候选。不能据此断定 TE 这件产品的实际齿数、弹片厚度和预压。'],
      [link('NASA-STD-7009B','https://standards.nasa.gov/sites/default/files/standards/NASA/B/1/NASA-STD-7009B-Final-3-5-2024.pdf#page=68')+' · '+link('接触动力学实测研究','https://arxiv.org/abs/1702.07252'),'区分数值复核和独立试验验证。现有结果仅针对本文所列的输入、接触表示和求解设置。'],
      [link('MuJoCo 3.3.7','https://mujoco.readthedocs.io/en/3.3.7/modeling.html#solver-parameters'),'接触求解参数、约束与积分步长。通过局部同指令试验单独检验数值敏感性。']],'compact source')
    w+='<h3>如何追溯</h3><p>本机用“打开模型”进入双环境对照、三维实手回放和四套 CAD。公开包提供模型、数值记录和复建程序。完整三指手原件、个人照片和设备编号不随包分发。运行复建程序需要持有原 L 研究工程。回放腕部还需要原总装表面。</p>'
    e=read(E/'独立复建.json');assert len(e['models'])==4 and all(a['items']==145 for a in e['models'].values())
    w+=f'<p class="note">独立复建的四套模型各有 145 个非缓存文件与本次使用的副本一致。原 L 登记摘要前 24 位　<code>{doc["source"][:24]}</code><br>修正后整程　<code>{sha(E/"统计.json")[:24]}</code><br>修正前对照　<code>{sha(P/"统计.json")[:24]}</code></p>'
    sheet('依据与复建　/　不含用户原始图片和手部资料包','参考资料与使用边界',w,box)
    assert len(box)==14
    out=(here/'样式.in').read_text()+''.join(box)+'</body></html>'
    return out,n
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--strict',action='store_true')
    a=p.parse_args();s,n=make(a.strict)
    dest=ad/'接触与装配核验.html';tmp=dest.with_suffix('.new');tmp.write_text(s);tmp.replace(dest)
    print('report',n,'/64',len(s))
