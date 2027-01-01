"""Build the editable local HTML from the validated tables and plots."""
from pathlib import Path
import numpy as np,html,csv,math,json
here=Path(__file__).resolve().parent;root=here.parents[1];v=root/'验证'
def js(p):return json.loads((v/p).read_text())
def csvrows(p):
 with (v/p).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def tbl(headers,rows,cls='n'):
 def line(tag,x):return '<tr>'+''.join(f'<{tag}>{i}</{tag}>'for i in x)+'</tr>'
 return '<div class="tab"><table class="'+cls+'"><thead>'+line('th',headers.split('|'))+'</thead><tbody>'+''.join(line('td',x)for x in rows)+'</tbody></table></div>'
def notes(s,warn=False):return '<div class="note'+(' orange'if warn else '')+'">'+s+'</div>'
def metrics(*items,small=False):
 return '<div class="feature'+(' small'if small else '')+'">'+''.join(f'<div><b>{n}</b> <i>{unit}</i><span>{label}</span></div>'for n,unit,label in items)+'</div>'
def links(*t):return '<div class="ref">'+''.join(f'<a href="{f}">{label} ↗</a>'for f,label in t)+'</div>'
def lookup(seq,**conds):return next(q for q in seq if all(str(q[k])==str(val)for k,val in conds.items()))
def img(p,alt,h):return f'<figure><img alt="{alt}" src="{p}" style="max-height:{h}px"></figure>'
def plot(title,unit,series,xticks,yticks,height=193,markers=(),w=658,xunit='',colors=None):
 pal=colors or ['#1169a1','#10806e','#c56428','#7f5792']
 L,R,T,B=47,w-16,32,height-31
 x0,x1=xticks[0],xticks[-1];y0,y1=yticks[0],yticks[-1]
 X=lambda x:L+(x-x0)/(x1-x0)*(R-L)
 Y=lambda y:B-(y-y0)/(y1-y0)*(B-T)
 text=lambda x,y,t,a='middle',c='#4e6a76',s=11.8:f'<text x="{x:.2f}" y="{y:.2f}" fill="{c}" text-anchor="{a}" font-size="{s}">{html.escape(str(t))}</text>'
 line=lambda x,y,a,b,c='#dce6e8',W=1,d='':f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{a:.1f}" y2="{b:.1f}" stroke="{c}" stroke-width="{W}" stroke-dasharray="{d}"/>'
 s=f'<div class="sheet"><div class="item">{title}<span>{unit}</span></div><svg class="plot" viewBox="0 0 {w} {height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{html.escape(title)}">'
 leg=5
 for i,(name,x,y)in enumerate(series):
    s+=line(leg,12,leg+16,12,pal[i],2.6)+text(leg+22,16,name,'start',s=11.8);leg+=42+sum(12 if ord(c)>127 else 7 for c in name)
 for y in yticks:
    s+=line(L,Y(y),R,Y(y),'#a7bcc7'if y==0 else '#e1e9ed')+text(L-8,Y(y)+4,f'{y:g}','end')
 for j,x in enumerate(xticks):
    a='start'if j==0 else'end'if j==len(xticks)-1 else'middle'
    s+=text(X(x),B+21,f'{x:g}'+(xunit if j==len(xticks)-1 else''),a)
 for j,(w0,w1,label)in enumerate(markers):
    l,r0=X(w0),X(w1)
    s+=f'<rect x="{l:.2f}" y="{T}" width="{max(1.6,r0-l):.2f}" height="{B-T}" fill="#f4e1ce" fill-opacity=".85"/>'
    if label:s+=text(.5*(r0+l),T+13,label,'middle','#95461f',11)
 for j,(name,x,y)in enumerate(series):
    x=np.array(x);y=np.array(y);mask=(x>=x0)&(x<=x1)&np.isfinite(y);x=x[mask];y=y[mask]
    assert len(x)>1,(name,len(x))
    # Preserve chronological extrema, including peaks narrower than a screen pixel.
    points=np.arange(len(x))
    if len(points)>1650:
       ix=[0];step=max(2,len(points)//760)
       for i in range(1,len(points)-1,step):
          k=y[i:i+step];ix.extend(sorted(set([i+k.argmin(),i+k.argmax()])))
       points=np.unique(ix+[len(x)-1])
    yhi=max(y);ylo=min(y)
    if yhi-y1>.005 or y0-ylo>.005:print('Axis warning',title,name,round(ylo,4),round(yhi,4))
    curve=' '.join(f'{X(x[i]):.2f},{Y(y[i]):.2f}' for i in points)
    s+=f'<polyline points="{curve}" fill="none" stroke="{pal[j]}" stroke-width="1.83" stroke-linecap="round" stroke-linejoin="round"/>'
 return s+'</svg></div>'
book=[]
def page(cat,title,lead,content):
 n=len(book)+1
 book.append(f'''<section class="page" id="s{n}"><header class="head"><b>J599　/　第五版</b><span>{cat}</span></header>
 <div class="inner"><h2>{title}</h2><p class="lead">{lead}</p>{content}</div>
 <footer class="foot"><span>苏州闽航　·　25 号壳　·　25-35　·　工程复核</span><b>{n:02d}　/　@@</b></footer></section>''')
folder=v/'三维'
raw={k:np.load(folder/f'{k}_7680.npz')['trace']for k in 'ABC'}
q={k:js(f'三维/{k}_7680_读数.json')for k in 'ABC'}
cx={k:js(f'同轴/{k}_同轴.json')for k in 'ABC'}
g={k:js(f'插芯/{k}_插芯.json')['tests'][0]for k in 'ABC'}
cases=js('汇总/验算.json')['cases']
comp=csvrows('同驱动对照/第四与第五版.csv');motion=csvrows('同驱动对照/力路与离散.csv')
geom=js('几何/交付核查.json')['builds'];u=js('三维换向/实牙换向.json')
names=['A　两端空孔','B　仅插座装孔','C　满针配接']
path='视图/渲染/'
def coords(i):return chr(65+i)
def shade(x):return f'<span class="k">{x}</span>'
def short(x):return f'{float(x):.3f}'
def forces(k):return np.loadtxt(v/f'插芯/{k}_插芯.csv',skiprows=1,delimiter=',')
def table_q(x,fields):return [[r[f]for f in fields]for r in x]
page('01　/　选型与结论','J599 连接器结构与接触力学','对接件为 J599/26FJ35PN 直式插头与 J599/20FJ35SN 方盘插座。使用者确认两端为空孔。检查手中样件时请从 A 版开始。',
'''<figure class="hero"><img src="视图/渲染/样件外形.png" alt="左侧绿色插头与右侧方盘插座，无金属接触件"></figure>
<figcaption>由交付的 A 版网格渲染。两端朝向为展示所作调整。零件标记为示意。</figcaption>'''+
metrics((short(q['A']['preseat_Nm']),'N·m','到达金属止口前的驱动峰'),(f"{u['overall_deg']:.2f}",'°','约 200° 处反拧总行程'),(f"{u['x1_mm']-u['x0_mm']:.3f}",'mm','螺母相对本体后移'))+
'''<h3>同一外驱下，装针状态改变了末段负载</h3>'''+
tbl('配置|有效针孔对|抵肩前峰¹|限 1.50 N·m|原驱动保持²',
 [[names[i],t['active_pairs'],f"{t['spatial_before_stop_Nm']:.3f} N·m",shade('保持')if t['limit150_held']else'未抵肩',f"{t['hold_2s_N']:.1f} N"]for i,t in enumerate(cases)])+
'''<p class="small">¹ 三维 7,680 Hz 台架，统计首次出现止口力之前的输入峰。² 原驱动卸除后，两秒内最小止口力。只有 A 的限扭分支也保持住，两秒最低值约 63 N。</p>'''+
notes('<strong>1.14 N·m 是当前假设下的量级。</strong> 手柄抵肩后仍继续转动，A 的驱动峰会上升到 2.31 N·m。后者取决于施加的预紧。两者均未经过样件扭矩仪标定。')+
'''<p>A、B 走完原指令后分离。C 无夹持撤离时倾斜并再次触碰插座。旧地面抓持只做位姿和受力复查，未验证整机成功率。</p>'''+
links(('打开模型.html','三维检视与回放'),('换向游隙.html','空程图解'),('验证/汇总/三版摘要.csv','三版数据'),('说明.md','运行说明')))
page('02　/　实物与图纸','哪些由样件确认，哪些仍是假设','外部尺寸按接口图核对，运动规律以样件观察为准，隐藏结构按可行方案重建。',
img(path+'两侧孔位.png','左为插座，右为插头，128 孔对应',221)+
'''<figcaption>两端正视，左右互为镜像。A 保留绝缘体、胶唇和保持夹，未安装金属插针或插孔。</figcaption>
<h3>样件观察与工程处理</h3>'''+
tbl('观察|对应的模型处理',[
 ['F1、F2　空孔、黑环随转','以 A 对应实物。黑环归入螺母刚体，质量和碰撞面同步转移。随动平移及实际材质仍待核实。'],
 ['F3、F4　约 1 mm，空转顺滑','平面游隙取 1.05 mm，空程中没有跨隙预压。松手时的微弱回弹未标定。'],
 ['F5、F6　重拉双向各四卡','四阶对称后止推轮廓。每 90° 重复是工程推断，25 N 是台架载荷。'],
 ['F7、F8　空程约 60°，三卡','首卡 100°–110° 用于给一个起扣定相。后两处角位与载荷由模型计算。']], 'tight')+
'''<h3>厂图与标准分开核对</h3>
<p>两份苏州闽航规格书的文件名与图内 P、S 后缀相反。图内为 /20FJ35PN、/26FJ35SN。本版按确认的采购组合指定针孔方向，厂图只取相应壳号的外形尺寸。</p>'''+
tbl('项目|名义值|核对依据',[
 ['插头外径、长度','Ø48、31 mm','苏州闽航 /26 同壳图。Glenair 对照为 30.99 mm。'],
 ['插座方盘、厚度、长度','46、3.2、31.5 mm','苏州闽航 /20 及 MIL-DTL-38999/20G'],
 ['五键 N 方位','0°、80°、142°、196°、293°','MIL-DTL-38999M 图 3'],
 ['25-35 排列','128 个 22D 孔位','MIL-STD-1560C 图 9，与所附 CSV 逐孔比对']], 'tight')+
notes('标准和厂图没有给出这只实物的内部分载、摩擦系数或胶料曲线。外形和孔位相符，仍不能据此认证内部构造。',True)+
links(('验证/来源/接口逐项.csv','尺寸行表'),('验证/来源/图9坐标.json','128 孔坐标'),('样件记录.json','观察分级'),('验证/来源/文件来源.json','原件清单')))
page('03　/　机械结构','螺母、止推环与尾环怎样装在一起','前肩与壳体制成一体。后止推环从电缆端装入，由槽和挡圈定位。黑尾环最后装上，随螺母转动。',
'''<figure class="assembly"><img src="视图/渲染/螺母与防松件.png" alt="螺母后止推分解"><p><span>黑尾环</span><span>开口挡圈</span><span>后止推环</span><span>连接螺母</span><span>插头壳体与屏蔽簧</span></p></figure>
<figcaption>为辨认零件，沿轴向拉开显示。内部锁舌、止转槽及挡圈是可检验的候选结构。</figcaption>
<h3>装入顺序和几何余量</h3>'''+
tbl('先后|配合位置|名义结果',[
 ['01　从尾端装上螺母','内唇半径 19.19 越过 18.84 后轴颈','径向余量 0.3500 mm'],
 ['02　向前推到挡肩','内牙半径 19.9644 越过 19.84 前肩','径向余量 0.1244 mm'],
 ['03　内唇压住前肩','有效承压环宽 19.84 − 19.19','宽度 0.6500 mm'],
 ['04　止转、装挡圈和尾环','后止推环与螺套后腔、尾环与挡圈','径向余量 0.24、0.25 mm']], 'tight')+
notes('<strong>附件有一处数值冲突。</strong> 保留其给出的两处半径，得到 0.1244 mm，未达全程 0.14 mm 的另一个建议。单独换入最小内牙小径时只剩 0.0355 mm，尚未扣除偏心和制造误差。',True)+
'''<p>149 组非干涉装拆姿态没有实体交叠，10 组故意压入均能检出。另查 46 组配坡、12 组非圆挡圈、21 组牙侧间隙及 20 组接口实体布尔。外键相对转动约 0.427° 时预计先贴边，STEP 在 0.40° 无交叠、0.46° 检出交叠。</p>
<h3>按零件实体重新积分</h3>'''+
tbl('配置|插头 g|插座 g|实体数|网格实例数',[[names[i],f"{g0['plug_g']:.3f}",f"{g0['socket_g']:.3f}",g0['solids'],g0['glb_instances']]for i,g0 in enumerate(geom.values())],'n tight')+
'''<p class="small">螺母组 19.2065 g，轴向转动惯量 9.2024 kg·mm²。黑尾环按 1.35 g/cm³ 估计，贡献 0.6131 g、0.2761 kg·mm²，较未计入尾环增加 3.09%。未计线束和尾附件。</p>'''+
links(('验证/几何/结构与装拆.md','结构和装拆路径'),('验证/几何/装拆尺寸链.csv','尺寸链'),('验证/力学/CAD质量分解.csv','实体质量分解')))
p=raw['A'];z=np.load(v/'三维换向/实牙换向.npz');x=np.vstack((z['approach'][-1],z['reverse']));t=x[:,0]-x[0,0];shell=x[0,1]-x[:,1];nut=shell+x[:,2]-x[0,2]
page('04　/　换向试验','反拧约 60° 时，螺母在沿轴走','中途反向时，承力牙侧先换边，螺母再沿导程移动。推到另一端之前，本体只需移动很小的距离。可以用一个有轴向游隙的螺母解释这段运动。',
metrics(('9.01','°','0.19064 mm 名义牙侧差'),('49.61','°','1.05 mm 平面游隙'),('58.61','°','两段按未舍入值合计'))+
'''<div class="eq">反向空程 ≈ 360° ×（轴向牙隙 + 可用游隙）÷ 每圈导程 7.62 mm</div>
<p>三头螺纹的螺距为 2.54 mm。保持同一牙隙，平面游隙在 1.00–1.08 mm 间变化，几何空程约 56.25°–60.03°。全部公差独立取极端时包络更宽，不能作为统计分布。</p>'''+
plot('从碰牙后约 200° 反转，A 版','轴向后退 mm',[('螺母对插座',t,nut),('本体对插座',t,shell),('螺母相对本体',t,x[:,2]-x[0,2])],[0,.5,1,1.5,2],[0,.3,.6,.9,1.2],208,[(0,.03,'')],xunit=' s')+
'''<figcaption>图取起始两秒。先施加 0.25 N·m 约 30 ms，再施加 0.01922 N·m 持续 10 s。角阻尼为 0.030 N·m·s/rad。指令包含克服检具阻尼所需的部分。</figcaption>'''+
tbl('三维起点|短脉冲|随后 10 秒|累计反转|螺母后退|本体后退',[[f"{u['start_after_touch_deg']:.2f}°",f"{u['pulse_deg']:.2f}°",f"{u['hold_deg']:.2f}°",f"{u['overall_deg']:.2f}°",f"{u['nut_out_mm']:.4f} mm",f"{u['body_out_mm']:.4f} mm"]],'n tight')+
'''<h3>反转后，再推拉十秒</h3>
<p>同轴试验每秒交替推 35 N、拉 35 N，合计五轮。单插头的行程约 1.05 mm。配接后保留小扭矩并允许本体沿轴移动，第五轮的相对行程约 0.192 mm。反转已把螺母带到后挡，固定本体时同一阶段仅余微量压缩。</p>'''+
notes('固定当前转角、本体和插座时，能纯轴向窜动的范围受牙侧限制。要跨足约 1 mm，通常还需要同时回转，或让本体移动。初始相位若先碰到凸起，空程还会缩短。')+
'''<p class="small">另一组在 D = 12.50 mm 处给 60° 手柄指令，A/B 的螺母实际转 59.99°，相对后移 1.033 mm。本体退 0.046 mm。前 59° 含起动的峰值约 0.0567 N·m，未达到附件的 0.02 N·m 建议。</p>'''+
links(('换向游隙.html','交互几何'),('验证/三维换向/实牙换向.json','原生步结果'),('验证/同轴/换向/推拉.csv','推拉各轮'),('验证/几何/三起扣首次后贴.csv','起扣差异')))
bare=np.load(v/'单插头三维/-25N_CCW_15360.npz')['trace'];fwd=np.load(v/'单插头三维/-25N_CW_15360.npz')['trace']
bare0=np.load(v/'单插头三维/+0N_CCW_15360.npz')['trace']
az=lambda a:abs(np.degrees(a[:,1]-a[0,1]))
ramp=[]
for k in 'ABC':
 a=raw[k];s=q[k];t0=s['start_reverse_step'];a=a[t0-1:s['last_thread_step']+1];ramp.append((k,np.degrees(a[0,3]-a[:,3]),a[:,11]))
page('05　/　防松机构','为什么单插头四卡，配接后是三卡','四个重复位置不等于每次旋松都受力四次。要产生越坡阻力，螺母还必须压住后止推面。拧紧时主要由另一端的光滑前肩传力。',
plot('单插头固定本体，沿电缆方向重拉 25 N','驱动绝对值 N·m',[('逆时针',az(bare),abs(bare[:,5])),('顺时针',az(fwd),abs(fwd[:,5])),('无轴力',az(bare0),abs(bare0[:,5]))],[0,60,120,180,240,300,360],[0,.08,.16,.24,.32],149,xunit='°')+
'''<figcaption>横轴从各自取样窗起点计，正反两向从相反侧入坡。三维检具每向各四峰，约 0.237 N·m，间隔 90°。单峰近停约 20.5 ms。自由空转时没有常预紧。</figcaption>'''+
plot('配接后从预紧位置向松端转','后坡法向合力 N',[('A 空孔',*ramp[0][1:]),('C 满针',*ramp[2][1:])],[0,50,100,150,200,250,300,325],[0,25,50,75,100,125],161,[(105,112,''),(195,202,''),(285,292,'')],xunit='°',colors=['#0b766b','#c25b28'])+
tbl('三维主试验|坡脚入口 °|坡内驱动峰 N·m|连续减速 ms',
 [[k,' / '.join(f"{p['from_deg']:.1f}"for p in q[k]['loaded_rear']),' / '.join(f"{p['peak_drive_Nm']:.3f}"for p in q[k]['loaded_rear']),' / '.join(f"{p['old_dwell_ms']:.1f}"for p in q[k]['loaded_rear'])]for k in 'ABC'],'n tight')+
'''<p>起松后约 15° 经过一处坡脚，后止推面尚未承力。约 105°、195°、285° 处才出现三次受载越坡。约 325° 时主试验最后一次观察到牙面力。再继续拉和转，可轻触下一个凸起，已经超出这段配接行程。</p>
<h3>转速与手感如何对照</h3>
<p>旧近停标准为角速度绝对值低于 0.0775 rad/s，连续至少 10 ms。三维中 A、B 分别有三段。C 有五段，其中一段位于起松附近，一段约 122°，与平台重新承载有关。三种配置旋紧行程均无近停。</p>'''+
notes('同轴台架的 A 第三次减速只维持 7.83 ms，仍有受载反矩峰。把每次近停等同于人手感到的一卡，会漏计或重复计算。首卡角度用于定相，不能再作为独立预测精度。',True)+
links(('三次越坡.html','三处越坡回放'),('验证/三维/三维后坡.csv','各坡读数'),('验证/同轴/机构/机构.csv','机构消融'),('验证/三维/近停计数.csv','计数敏感性')))
co=np.load(v/'同轴/A_同轴.npz')['trace'];a=raw['A']
point=next(xx for xx in csvrows('同轴/末段/同起点外驱.csv') if xx['case']=='A' and '实际抵肩' in xx['variant'])
page('06　/　传力路径','到位力矩和最后一下要分开看','先抵住金属止口，再施加多少预紧，是两个不同问题。此处三维台架允许插头本体平移与转动，外驱只沿轴施力并施加弹性手柄扭矩。',
plot('A 版的完整加载历史','驱动扭矩 N·m · 正值旋紧',[('三维 7,680 Hz',a[:,0],a[:,5]),('同轴 128 kHz',co['t'],co['drive']/1000)],[0,1,2,3,4,5,6,7,8,9,10],[-1.5,-.5,0,1,2,2.5],195,[(4.45885,4.854,''),(4.854,5.084,'')],xunit=' s')+
'''<figcaption>约 4.459 s 首次抵肩，随后继续预紧。4.854–5.084 s 原保持窗内外驱为零，约 5.254 s 开始反向。峰值在原始时间步统计，图上同轴曲线为 1 ms 平均值。</figcaption>
<div class="route">螺母一侧沿工作牙面传力给插座，另一侧通过光滑前肩推动插头壳体。到位后金属止口也分担轴力。</div>
<h3>用另一个算法检查是否重复计力</h3>
<p>在充分滑动、轴线对准、刚要抵肩的条件下，三头 60° 牙的等效中径半径约 20.199 mm，升角 3.436°。取牙面摩擦系数 0.12 和前肩摩擦系数 0.10。统一换算后，牙面的等效力臂为 4.044 mm，前肩约 1.952 mm。</p>
<div class="eq">扭矩估算（N·m）＝ 轴向阻力（N）×（4.044 + 1.952）÷ 1,000</div>'''+
tbl('配置|直推合力 N|牙面 N·m|前肩 N·m|复算合计|同轴|三维',[[i['case'],f"{float(i['force_N']):.2f}",short(i['thread_Nm']),short(i['front_Nm']),short(i['sum_Nm']),short(i['coax_before_stop_Nm']),short(q[i['case']]['preseat_Nm'])]for i in csvrows('力学/抵肩前量级.csv')],'n tight')+
'''<p>在这个限定条件下，3 N·m 约对应 500 N 轴向阻力，10 N·m 约对应 1,668 N。A 的插芯与屏蔽合力约 187 N。本组计算不支持“抵肩前必须用 10 N·m”的解释。</p>'''+
notes('同轴 A 抵肩前最后 5° 内，螺母推进约 0.105 mm，驱动从 0.84 升到 1.12 N·m。抵肩后再给手柄 5°，螺母本身只多转约 0.09°。主试验手柄实际多给约 19°，所以会记录到更高的预紧峰。')+
links(('验证/力学/等效力臂.json','等效力臂'),('验证/力学/各项拆分.csv','分项复算'),('验证/同轴/末段/同起点外驱.csv','末段分支'),('验证/同驱动对照/分深度力矩.csv','逐段力矩')))
ff=[forces(k)for k in 'ABC']
rt=js('密封对照/圆角效应.json')['results']
rtest=np.loadtxt(root/'材料/局部回线/反肩圆角/尖角与圆角.csv',skiprows=1,delimiter=',')
page('07　/　胶料与密封','190 N 到底代表哪一种状态','周边密封名义初触深度 14.605 mm，抵肩深度 15.0114 mm，轴向闭合量为 0.4064 mm。另有 128 个孔周胶唇，装针与否会改变它们的变形空间。',
plot('恒速 1 mm/s 推入，密封合力随插深变化','仅两处密封 N',[(k+' '+['空孔','仅装孔','满针'][i],x[:,0],x[:,2])for i,(k,x) in enumerate(zip('ABC',ff))],[14.25,14.4,14.55,14.7,14.85,15.02],[0,50,100,150,200,250,300],177,xunit=' mm')+
tbl('抵肩处|周边密封 N|孔周合计 N|两者合计 N|屏蔽摩擦 N|针簧 N',
 [[k,f"{h['end_table_annulus']:.2f}",f"{h['end_table_lip']:.2f}",shade(f"{h['end_seal_N']:.2f}"),f"{h['end_shield_N']:.2f}",f"{h['end_pin_N']:.2f}"]for k,h in g.items()],'n tight')+
'''<p>190.87 N 是 C 满针的名义密封合力。你的空孔 A 对应 170.78 N。单孔胶唇外径取 1.31 mm，自由内径 0.70 mm。材料用大变形接触模型，名义剪切模量 G = 1 MPa，尚无原厂配方数据。</p>'''+
plot('A 版插座前板后缘，改动 0.010 mm 的影响','卸载时孔周合力 N',[('尖角',rtest[:,0],rtest[:,8]),('圆角 0.010 mm',rtest[:,0],rtest[:,3])],[14.25,14.4,14.55,14.7,14.85,15.02],[-80,-40,0,40,80],163,xunit=' mm')+
'''<figcaption>卸载从右向左读。胶唇扩展到孔板背后，反肩法向力在轴向的投影可以朝内。A 的负峰可分为 −80.85 N 与 +10.44 N，两处的局部正压力均不为负。</figcaption>'''+
notes('同一加载起点下，尖角和 0.010 mm 圆角的最低回拉反力分别约 −70.41 N 和 −12.48 N。将两条完整路径传入同轴求解，抵肩前峰由 1.121 变为 1.021 N·m。两种形状都未经实物确证。保留名义表和圆角对照。',True)+
'''<p class="small">将两处胶料的 G 同步改为 0.8 与 1.5 MPa，A 的抵肩前峰分别约 0.916 与 1.634 N·m。这个敏感性区间不代表样件误差分布。孔周卸载峰还会随网格、步长和局部小倾角而变。</p>'''+
links(('材料/局部回线/局部换向检具.html','交互单孔检具'),('材料/局部回线/反肩圆角/说明.md','后缘圆角'),('验证/密封对照/圆角效应.json','同输入复算'),('验证/密封对照/加载史对照.csv','128 孔局部历史')))
t=ff[2]
page('08　/　簧片与接触','接触面和材料刚度分别怎么核对','插芯检具单独测算接触反力。整程再把各处压力、摩擦和力矩传到自由运动的插头，避免直接把一条旋紧力矩曲线写入模型。',
plot('插芯独立直推 · 满针状态','力 N',[('屏蔽簧轴向分力',t[:,0],t[:,3]),('128 对针簧合力',t[:,0],t[:,1])],[8.5,9.5,10.5,11.5,12.5,13.5,15.02],[-20,0,25,50,75,100,125],192,xunit=' mm')+
'''<h3>36 片屏蔽簧</h3>
<p>保留 8.12 mm 前缘，候选冠峰位置从 10.505 前移到 9.45 mm。厚度 0.107 mm。用二次四面体单元计算片簧柔度，再求受压位置与倒角接触。按与五处键槽的角度相交扣除覆盖。运动状态中另解切向弹性和摩擦锥。</p>'''+
tbl('独立对照|首次几何接触 D|径向平台力|在 D = 10.22 mm 的净拔阻',
 [['旧冠峰 10.505 mm','9.271 mm','131.40 N','−1.14 N'],['候选冠峰 9.450 mm','8.966 mm','91.48 N','+13.57 N']],'n tight')+
'''<p>按摩擦系数 0.18，径向平台力对应 16.47 N 的充分滑动摩擦。名义针簧约在 D = 11.771 mm 开始接触，几何先行量约 2.805 mm。这个距离不能证明导通时刻。</p>
<h3>128 对 22D 针与插孔</h3>
<p>每个插孔有两片夹簧，插针直径 0.770 mm。铜合金弹性模量取 127.553 GPa，泊松比 0.30，摩擦系数 0.25。各厚度单独重算柔度和接触力。入针峰与最终密封峰不在同一插深。</p>'''+
tbl('夹簧厚度|入口峰 N|稳滑 N|抵肩前峰¹ N·m|旋松峰¹ N·m',
 [['0.120 mm · 主版','95.99','69.70','1.660','1.342'],['0.140 mm','127.38','92.45','1.797','1.471'],['0.150 mm','145.35','105.49','1.875','1.647']],'n tight')+
'''<p class="small">¹ 同轴台架 128 kHz。入口峰与稳滑列只含针簧，扭矩列计入完整连接器。主版未用高载试件替换，厚度、槽宽、镀层和摩擦均未从样件实测。</p>'''+
links(('材料/材料与接触.md','材料计算'),('材料/验证/屏蔽簧独立核对.csv','屏蔽簧'),('验证/插芯/C_插芯.csv','插芯分力'),('验证/同轴/步长/整程.csv','载荷试件')))
page('09　/　承压与偏载','后坡可以传力，局部承压仍需验证','用两面配合的短平顶和圆滑过渡取代窄圆顶。把前肩、平台、斜面、止转键与开口挡圈分开核算，避免把总扭矩全部算给一个零件。',
img('验证/几何/止推与配坡.svg','前肩、后平台与两面配坡的三种状态',328)+
'''<figcaption>名义升程 0.25 mm，平均半径 20.4 mm，直坡斜角 15.69°。配坡的等效作用半宽约 4.449°。平段可用行程 1.05 mm，到坡顶减至 0.80 mm。</figcaption>
<h3>从真实时序取载荷，再看分载是否均匀</h3>'''+
tbl('三维入坡过渡|持续 ms|平均法向 N|四条均载 MPa|两条分载 MPa|单条偏载 MPa',
 [['A 第一坡','20.31','19.67','238','337','476'],['A 第三坡','22.92','17.16','223','315','446'],['C 第一坡','8.85','93.65','515','729','1,031'],['C 第二坡','4.04','50.27','372','526','744']],'n tight')+
'''<p>表中压力是按赫兹线接触估计的中心压力。只在过渡曲面使用，有效长度 1.70 mm，等效模量 56.72 GPa。第一坡满针时的载荷较集中，若仅单条承力，局部压陷风险显著增大。</p>
<p>前挡肩整面平均压强约 4.9 MPa，若只压住一个象限则接近 20 MPa。C 后止推环的止转键按双键分担约 70 MPa、单键约 141 MPa。开口挡圈装入时约 332 MPa 的估计弯曲应力，属于装拆工况。</p>'''+
notes('总法向载荷、局部中心压力与材料等效应力含义不同。没有硬度、镀层、实际圆角、偏心分载和疲劳数据，以上不能判断零件的额定扭矩或寿命。',True)+
links(('验证/载荷承压/说明.md','分载与窗口'),('验证/力学/端面线接触敏感性.csv','接触敏感性'),('验证/几何/止推与配坡.svg','放大剖面'),('验证/力学/挡圈装拆复核.json','挡圈装入')))
trace=csvrows('抓持/118_传矩分段.csv')
series=lambda label:np.array([float(x[label])for x in trace])
fr=groupdigits=[r for r in csvrows('抓持/分指滑移.csv')if r['action']=='118']
old=js('抓持/旧抓历史.json')['records'][0]
page('10　/　地面失败存档','手腕转了 51°，角度损失在哪里','旧地面满针存档 C_L01 的动作 118 中，手掌相对螺母多转了约 50°。这段相对运动发生在手指与螺母之间，和螺母相对插头本体的换向空程分属两处运动。',
metrics(('51.414','°','掌部沿轴转角'),('1.354','°','螺母沿同一轴的转角'),('1.345','°','螺母相对插头本体转角'))+
plot('同一抓持中两者角度逐渐分开','角度 °',[('掌部',series('end_s'),series('palm_deg')),('螺母相对本体',series('end_s'),series('relative_nut_deg'))],[0,1,2,3,4,4.63],[-10,0,15,30,45,60],154,xunit=' s')+
tbl('实际受力接触|平均位置 s|后光面冲量占比|净周向滑移|平均法向力',
 [[i['digit']+' 指',f"{float(i['axial_position_mm']):.2f} mm",f"{100*float(i['smooth_normal_share']):.2f}%",f"{float(i['net_slip_mm']):.2f} mm",f"{float(i['mean_normal_N']):.2f} N"]for i in fr],'n tight')+
'''<p>97.60% 的法向冲量位于 s &gt; 16.34 mm 的后段光面，完整滚花区只占 1.31%。三根手指的滑移分别计算，不能相加。编译后的螺母接触面含 396 块金属和 28 块随动黑环，五个滚花截面都能辨认出 8 处宽槽与 120 道细纹。</p>
<h3>把所有扭矩放到同一 100 ms 窗口</h3>'''+
tbl('量|扭矩 N·m|含义',[
 ['旧抓实际峰','0.878','包括约 0.269 法向传矩和 0.610 摩擦传矩'],
 ['保留原轴向负载的上界','0.974','固定原接触点、法向力和每点轴向摩擦分量'],
 ['放宽摩擦方向的上界','1.048','仍固定原有法向力，忽略其他方向需求'],
 ['第五版 C 抵肩前峰','1.534','同为 100 ms 滑动均值的最大值']], 'tight')+
notes('按动作 118 的握位和法向力，传矩低于满针台架需求。这个上界只对应当时的握法，不能当作电机额定值。')+
'''<p class="small">旧地面模型滚花外径为 47.5 mm，第四、五版为 48 mm。旧抓不能直接移植。复查两段历史轨迹共 255,251 个可配对触点，保留压入差和几何查询分歧。</p>'''+
links(('验证/抓持/传矩窗口.csv','传矩上界'),('验证/抓持/旧姿态复核.json','旧接触重映射'),('验证/抓持/截面逐项.csv','截面核查'),('验证/同驱动对照/同窗传矩.csv','同窗对比')))
page('11　/　数值复核','同一输入下，第四版和第五版差多少','三种配置使用逐值相同的 7 列驱动，初始插深和螺母位置采用同一几何基准。新旧物理模型有多处差异，整版差值包含几何、质量、接触和求解的共同影响。',
tbl('配置|第四版峰 N·m|第五版峰 N·m|增幅|新同轴峰 N·m|新三维与同轴之差',[[i['case'],short(i['S4_peak_Nm']),short(i['S5_peak_Nm']),f"{float(i['S5_peak_difference_percent']):.1f}%",short(cx[i['case']]['preseat_peak_Nm']),f"{float(i['S5_3D_vs_coax_percent']):.2f}%"]for i in comp],'n tight')+
'''<h3>微滑历史会改变摩擦的方向</h3>
<p>原三维试验在每一步按当前速度确定摩擦。横向和倾转速度来回变化时，一部分摩擦投影到了横向。现在为 36 片屏蔽簧和 256 个夹簧面分别保存切向形变，沿用同轴总刚度 350 N/mm 和每对针孔 100 N/mm。失去接触即清空该处储能。</p>'''+
tbl('C 抵肩前末段¹|屏蔽轴力 N|针簧轴力 N|驱动峰 N·m',[[j['formulation'],f"{float(j['zone_strip_N']):.2f}",f"{float(j['zone_pins_N']):.2f}",short(j['preseat_peak_Nm'])]for j in motion if j['case']=='C'and j['frequency']=='7680'],'n tight')+
'''<p class="small">¹ 力取 D ≥ 14.95 mm 到首次抵肩前的均值。峰值取整个抵肩前行程。48 区为每圈牙面的数值积分分区，螺纹本身仍为三头。相同短段，48 与 96 区的 C 驱动峰相差约 0.00012 N·m。</p>
<h3>先检查载荷收敛，再检查步长</h3>'''+
tbl('A 版三维频率|抵肩前峰 N·m|原窗止口力 N|中心越口|末段最大倾角',
 [[f"{h:,} Hz",short(js('三维/A_'+str(h)+'_读数.json')['preseat_Nm']),f"{js('三维/A_'+str(h)+'_读数.json')['min_hold_shoulder_N']:.2f}",'是' if js('三维/A_'+str(h)+'_读数.json')['exited']else '否',f"{float(lookup(csvrows('退出/端面与退出.csv'),case='A',hz=h)['max_tilt_deg']):.3f}°"]for h in (3840,7680,15360)],'n tight')+
'''<p>原 12 区粗步长对照在起松时有一步达到 64 次迭代上限，压力残差约 139 N。保留该反例。相同状态继续求解到 118 次，残差降到 5.87×10⁻⁶ N。正式代码在未收敛时继续迭代并拒绝超限结果。</p>
<p>三种主配置的投影力矩平衡误差小于 6×10⁻¹⁰ N·m。验证中逐点检查剪切回映、开离零力、能量收支，以及中断再启动后的 108 列时序。低残差只说明方程求解一致。</p>'''+
notes('插芯计算、同轴模型、三维模型共用部分材料假定。三者接近可以排查计算错误，不能替代对实物的独立测量。',True)+
links(('验证/同驱动对照/第四与第五版.csv','版本对比'),('验证/同驱动对照/滑移与储能.csv','能量复查'),('验证/差异定位/说明.md','原三维对照'),('验证/离散/C_离散.csv','分区变化')))
cr=np.load(v/'限扭/C_150.npz')['trace'];rr=np.load(v/'限扭/C_参考.npz')['trace'];a=raw['C'];gr=csvrows('空间边界/几何分离.csv')
page('12　/　保持与撤离','触针、抵肩、卸力和拔出是四件事','从每种配置自身的 4.000 s 存档继续。只限制正向外驱，模型力学参数与到达存档前的运动历史不变。卸驱后另开两秒保持分支。',
plot('满针 C 的限扭对照','插头本体深度 mm',[('原驱动',a[:,0],a[:,1]),('1.500 N·m',cr[:,0],cr[:,1]),('0.878 N·m',rr[:,0],rr[:,1])],[4,4.2,4.4,4.6,4.8,5,5.09],[14.3,14.5,14.7,14.9,15.1],179,[(4.854,5.084,'卸驱')],xunit=' s')+
tbl('1.50 N·m 限扭|最大插深 mm|是否碰到止口|原窗最低止口力|保持接触对数',[[t['case'],f"{t['limit150_max_depth_mm']:.5f}",'是'if t['limit150_held']else'否',f"{t['limit150_stop_window_N']:.2f} N",t['active_pairs']]for t in cases],'n tight')+
'''<p>满针 C 在 0.878 N·m 下最多推进到 14.513 mm。两组限扭都已有 128 对接触，却没有抵肩。无针 B 的 12 区试验曾在短窗保持、到约 0.474 s 失去止口力。48 区复算没有抵肩。表中采用加密结果。</p>
<h3>按原驱动继续，单独检查外缘是否还会碰到</h3>'''+
tbl('三维 7,680 Hz|中心越口时最小壳体间隙|首次包络分离¹|指令结束时',
 [[k,f"{float(r['initial_metal_gap_mm']):.4f} mm",f"{float(r['first_full_bound_ms']):.2f} ms"if r['first_full_bound_ms']else '未确认',shade('已分离')if r['final_disjoint']=='True'else '<b class="warn">仍有反力</b>']for k in 'ABC'for r in [lookup(gr,case=k,hz=7680)]],'n tight')+
'''<p class="small">¹ 从原台架中心越口的时刻算起。正壳体间隙只能证明当前无交叠。继续完整的外驱指令，A、B 先沿轴离开，此后在没有手和线束约束的条件下向侧面漂移。不能把投影深度当成再次插入。</p>
<p>C 开始分离后又倾斜。约 246 ms 后螺母前口与插座外牙重新接触，峰值约 14.35 N。该触点已单独加入。末段大角度翻转在常规装配姿态以外，不作为可用操作工况。</p>'''+
notes('3,840 Hz 的 A 版在退出时发生偏斜滞留。用同一时刻状态重放半秒，3,840 / 7,680 / 15,360 Hz 的导向法向力峰分别为 238.55 / 1.94 / 2.44 N。第一项是敏感的数值结果，不适合用于实物冲击估算。',True)+
links(('验证/同驱动对照/保持两秒.csv','延长保持'),('验证/空间边界/几何分离.csv','分离检查'),('验证/退出/同起点步长.csv','同起点退出'),('验证/退出/C_7680_末段表面.csv','实体复核')))
page('13　/　附件复核','七项纠错意见的取舍','按样件记录、标准图纸和接触方程逐项复核。第三版的问题不会自动继承到第四版，附件给出的内部尺寸与预计力值也需要分别核查。',
tbl('项|判断依据|第五版处理',[
 ['E1　周期','单插头重拉，正反转每圈各四卡。','采用四阶、90° 周期。配接时按后面真实承载计数。'],
 ['E2　轮廓','双向阻力排斥极端单向锯齿。窄圆柱顶承压过大。','两侧均配坡，各有 0.16 mm 平顶与圆滑过渡。没有写死卡点扭矩。'],
 ['E3　预紧','第三版复跑零位约 7.58 N。第四版已改变波垫支承。','取消跨越自由游隙的常预紧。微弱回弹缺少刚度数据。'],
 ['E4　黑尾环','实物随转，内部连接形式未知。','螺母与尾环同一刚体。后止推环、开口挡圈留在本体。碰撞和惯量同步。'],
 ['E5　装拆','后挡肩一体成形会阻挡套入。','单一体前肩、可拆后止推。内牙越肩 0.1244 mm 的余量需核实。'],
 ['E6　屏蔽簧','禁止给插座配合区涂润滑剂不能推出唯一摩擦值。','冠峰前移并重算 36 片反力。μ = 0.18 为估计，另做 0.10–0.22 对照。'],
 ['E7　摩擦及胶唇','旧备用入口有 0.45，第四版主牙面实际用 0.12。保持夹材质和后肩圆角未知。','统一牙面为 0.12，指垫为 0.45。保持夹按候选金属估算。保留有符号回拉和独立圆角对照。']], 'tight wide')+
'''<h3>八项测试如何验收</h3>'''+
tbl('项|已核实和未满足的数值条件',[
 ['T1　装拆','名义装拆、配坡和主动干涉检具可复算。全程 0.14 mm 建议未满足。'],
 ['T2、T3　裸转','自由和轻载均无近停。轻拉 3 N 的同轴驱动峰 0.02885 N·m，瞬时反矩峰 0.04273 N·m，后者超过 0.04。'],
 ['T4　重拉','25 N 两向各四次，相邻约 90°。约 20.5 ms 的近停时长低于附件预计量级。'],
 ['T5　换向','脉冲加小扭矩复现约 60°。另一套 12.5 mm 指令试验的起动峰与最终位移有差异。'],
 ['T6　整程','三版原驱动均能保持抵肩。不同解法和步长的近停计数、脱牙角与无夹持撤离存在差异。'],
 ['T7　消融','换平面均无行程近停。凸起换到前面后，C 正向 5 次、反向仍有 2 次。'],
 ['T8　文件','实体与显示网格按各自母本回读。GLB 对解析 STEP 整体体积差约 20–84 ppm，超过 1 ppm。']], 'tight')+
notes('因此保留为本地工程评审版。没有将“受载坡”改名为“近停”来通过验收，亦未把有限台架结果当作整次机器人装配通过率。',True)+
links(('验证/汇总/八项核对.csv','逐条对照'),('验证/同轴/T2至T7.csv','细目'),('验证/几何/格式比较.csv','格式回读'),('验证/汇总/验算.json','结构化结果')))
page('14　/　资料和使用边界','数据从哪里来，怎样复核','证据以实物观察、用户提供的规格书与建模包为主。互换产品和公开论文支持结构比较或计算方法，不能据此锁定苏州闽航内部零件。',
'''<h3>用户提供的文件</h3>'''+
tbl('资料|在本版中的用途',[
 ['苏州闽航 /20、/26 规格书','外形与安装接口。后缀冲突见第 2 页。具体出厂批号、内件图和扭矩记录未提供。'],
 ['MIL-DTL-38999M，图 3','壳号 25 的接口尺寸、三头工作螺纹、N 键和止口。版本范围按建模包所附文件。'],
 ['同规范 §3.4.4.1、表 VI 和表 VII','屏蔽簧与接触件的先后关系。25 号壳参考上限 4.6 N·m、最小分离扭矩 0.6 N·m。屏蔽簧条目 2–156 N 用于规定的壳体试验。'],
 ['§4.5.7、§4.5.27','加载方式、接线、配件、速度和循环数影响结果。A 空孔、B 单侧装孔与本版理想化台架不能直接用于标准判定。'],
 ['MIL-DTL-38999/20G 和 MIL-STD-1560C','方盘尺寸及第 152–154 印刷页的 25-35 孔阵。按两侧正视方向镜像。'],
 ['建模包内厂家样本与同系列专利','Amphenol、Glenair、泰兴领航等用于核对同系列接口和参考构造。外厂目录质量不用于反调密度。'],
 ['《J599 S5 重建纠错与工程修改规范》','梳理待证实的机制和八项对照。用户亲自确认的观察与附件建议分开登记。']], 'tight')+
'''<h3>外部交叉资料</h3><ol class="smallline">
<li><a href="https://quicksearch.dla.mil/qsDocDetails.aspx?ident_number=22497">DLA ASSIST · MIL-DTL-38999</a>。官方文件索引。本版参数定位使用随包 M 版的页码。</li>
<li><a href="https://www.fx361.com/page/2019/0103/17129222.shtml">《机电元件》2018 年第 6 期，J599 系列连接扭矩控制</a>。支持把中径轴向负载、螺纹升角与摩擦分项核算。</li>
<li><a href="https://ntrs.nasa.gov/citations/19900009424">NASA RP-1228，Fastener Design Manual</a>。用于复查螺纹及支承面摩擦对扭矩的影响。</li>
<li><a href="https://journals.sagepub.com/doi/10.1243/PIME_PROC_1959_173_022_02">Gent 与 Lindley，The Compression of Bonded Rubber Blocks</a>。用于理解受约束橡胶压缩时几何和边界的重要性。</li>
<li><a href="https://www.ht693.com/home/a/4/56pspa/resource/2024/08/20/66c40d1e2286b.pdf#page=4">航天电器 J599 使用说明 §3.1</a> 与 <a href="https://patents.google.com/patent/CN212304071U/zh">CN212304071U</a>。仅用于比较保持夹与可拆卡圈的可能做法。</li>
</ol>
<h3>最值得补测的三项</h3>
<p>① 同一对样件从起扣到刚碰止口的扭矩、转角与本体位移。② 单插头轴向推拉力、行程和撤力回弹。③ 胶料压缩曲线与孔板背缘形状。先确定这三项，再判断实物力矩误差或用于驱动选型。</p>'''+
notes('本版没有厂方内部剖面、材料批次报告或手持扭矩读数。控制策略、机器人额定能力、整机装配成功率和环境资格均未由本台架验证。')+
links(('验证/来源/文件来源.json','来源索引'),('模型/spec.json','模型参数'),('验证/汇总/验算.json','核查数据'),('说明.md','复现方法')))
style=(here/'报告样式.css').read_text()
nav='''<nav><b>J599 / 05</b><a href="打开模型.html">三维模型</a><a href="#s4">换向</a><a href="#s6">力矩</a><a href="#s7">密封</a><a href="#s10">三指</a><a href="#s12">退出</a><a href="#s13">附件逐项</a><a href="output/pdf/J599 第五版核查报告.pdf">PDF ↗</a></nav>'''
htmltext='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>苏州闽航 J599 第五版 · 结构与力学核查</title><link rel="icon" href="data:,"><style>'+style+'</style><body>'+nav+'<main>'+''.join(book).replace('@@',str(len(book)))+'</main></body></html>'
(root/'核查报告.html').write_text(htmltext)
print('pages:',len(book),'characters:',len(htmltext))
