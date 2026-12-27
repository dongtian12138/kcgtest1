function ctxFor(canvas) {
 const r=canvas.getBoundingClientRect(),scale=Math.min(2.4,devicePixelRatio||1)
 const w=r.width,h=r.height
 if(!w||!h)return null
 if(canvas.width!==Math.round(w*scale)||canvas.height!==Math.round(h*scale)){
  canvas.width=Math.round(w*scale);canvas.height=Math.round(h*scale)
 }
 const c=canvas.getContext('2d');c.setTransform(scale,0,0,scale,0,0);c.clearRect(0,0,w,h)
 return [c,w,h]
}
function keyFace(){
 const viewState=ctxFor(keyCanvas);if(!viewState)return
 const [c,w,h]=viewState
 function text(s,x,y,size,color='#23434b',align='center'){
  c.save();c.fillStyle=color;c.textAlign=align;c.font='500 '+size+'px system-ui, sans-serif'
  c.fillText(s,x,y);c.restore()
 }
 function poly(points,color,stroke) {
  c.beginPath();for(let p of points)c.lineTo(p[0],p[1]);c.closePath();c.fillStyle=color;c.fill()
  if(stroke){c.strokeStyle=stroke;c.lineWidth=.06;c.stroke()}
 }
 function disk(r,color){
  c.beginPath();c.arc(0,0,r,0,TAU);c.fillStyle=color;c.fill()
 }
 const keyed=t>=D.t0
 let dy=0,dx=0,R=0,ax=0,ay=0
 if(t>=D.t0&&t<=D.t1){
  let j=E.at(t)
  dx=K.v(j,0);dy=K.v(j,1);ax=K.v(j,2);ay=K.v(j,3);R=E.v(j,5)*rad
 }else if(keyed){
  let k=Q.row(t),j=1+17*7
  let a=new THREE.Quaternion(...D.socket.slice(3)).invert()
  const shift=v3(...k.slice(j,j+3)).sub(origin).applyQuaternion(a)
  let rel=a.multiply(new THREE.Quaternion(...k.slice(j+3,j+7))).multiply(new THREE.Quaternion(0,1,0,0))
  let eu=new THREE.Euler().setFromQuaternion(rel,'XYZ')
  dx=shift.x;dy=shift.y;R=eu.z;ax=eu.x;ay=eu.y
 }
 const rot=new THREE.Euler(ax,ay,R,'XYZ')
 const x=w*.50, y=h*.5+6,sc=Math.max(2,Math.min((w-26)/49,(h-104)/48))
 if(!keyed){
  text('插头尚未移至插座',x,y-12,16);text('选“轻压寻键”查看键、槽投影',x,y+16,13)
  return
 }
 c.save();c.translate(x,y);c.scale(sc,-sc)
 disk(22.8,'#446da0');disk(17.971,'#f3f7f8')
 for(const {az,half} of D.keys){
  c.save();c.rotate(az);c.fillStyle='#f3f7f8';c.fillRect(17.35,-half,2.8,half*2);c.restore()
 }
 c.save();c.translate(dx,dy);disk(17.837,'#228d80');disk(16.35,'#f3f7f8');c.restore()
 for(const {xy} of D.keys){
  poly(xy.map(([px,py])=>{let p=v3(px,py,.762).applyEuler(rot);return[p.x+dx,p.y+dy]}),'#0b736a','#00483d')
 }
 c.restore()
 text('五键相对槽向',x,y-29,13)
 text(fmt(R/rad,2)+'°',x,y+5,24,'#0a665e')
 text('真实错角 · 仿真后验',x,y+29,12)
 if(w>=545&&w/2>sc*23+85) {
  let cy=y-.02*h
  text('插座槽口',w-19,cy-9,13,'#385d90','right')
  text('键前缘',w-19,cy+12,13,'#00675f','right')
 }
}
function chapterTime(s){return Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0')}
function readout(){
 let n=axis(t),u=marks[n],r=E.row(t),z=B.row(t),a=pre.row(t),late=t>=D.t1
 let turn=turns.filter(row=>row[2]<=t+.00001).length
 let heading=u[2],intro=u[4]
 if(n===4){
   if(D.candidate>=0&&t>=D.candidate&&t<D.candidate+.5){heading='力降提示';intro='轴力下降只提示可能有入口。需要继续检查编码器进给和载荷。'}
   if(D.release>=0&&t>=D.brake-.25&&t<D.release){heading='小行程试插';intro='停止原来的扫动，检查载荷和沿轴的让位。'}
   if(D.release>=0&&t>=D.release&&t<D.restart){heading='卸力与退让';intro='消减载荷并调整位置，准备重新建立接触。'}
   if(t>=D.fall-.18){heading='确认让位';intro='检查小行程试插时的进给与轴力。端面的槽角只在事后显示。'}
 }
 if(n===5&&t>=D.t1)intro='本体越过 6 mm 后继续进给。这里重建腕力基准，工件、线缆和关节状态连续保留。'
 if(n===7){heading+='　'+turn+' / '+turns.length
   if(z[2]===6&&D.reverse.includes(z[1]))intro='换向退出卡阻，螺母实际回转。再抓后可以重新起扣。'
   else if(z[2]===6)intro='三指握住螺母旋进。腕部阻扭包含棘齿波动，螺母实转角由接触决定。'
   else if(z[2]===5)intro='该段停转，三指维持夹紧，先卸去轴向力，再松开螺母。'
   else if(z[2]===4)intro='手指按驱动轴反馈重新夹紧。回腕的转角不计入螺母实转角。'
   else intro='松指、退开、回腕，再接近螺母。螺母在螺纹和止推结构中自由响应。'
 }
 if(n===7&&t>=D.seat)intro='仿真已记录止口反力。控制器只能按腕部阻力和编码器判断何时撤手。'
 if(n===8&&t>=D.end-3)intro='三指已经撤离。末 3 秒止口反力最低 '+fmt(D.stopmin)+' N，螺纹与 128 个针位的载荷组持续受载。'
 $('phase').textContent=heading;$('story').textContent=intro
 $('stageTime').textContent=(n<3?'搬运前段':n<6?'触觉闭环':n<8?'旋进与换抓':'撤手保持')
 let rows
 if(n<3){
  let pos=Q.row(t),p=1+17*7
  rows=[['三指法向力合计',a[1]+a[2]+a[3],'N'],['插头端面高度',pos[p+2],'mm',1],['端面世界坐标 X',pos[p],'mm',1],['端面世界坐标 Y',pos[p+1],'mm',1]]
 }else if(!late) rows=[
  [n===4?'轴力 '+D.span_ms+' ms 均值':'滤后轴力',n===4?r[3]:r[2],'N',3],[n===4&&t>D.brake-1&&D.release>=0&&t<D.restart?'滤后轴扭矩':'编码器相对进给',n===4&&t>D.brake-1&&D.release>=0&&t<D.restart?r[11]:r[4],n===4&&t>D.brake-1&&D.release>=0&&t<D.restart?'N·mm':'mm',1],
  ['本体实际深度',r[6],'mm',3],['键槽实际角差',r[5],'°',2]]
 else rows=[['本体实际深度',z[5],'mm',3],['螺母相对本体实转',z[7],'°',1],
  [n===8?'止口法向力合计':'滤后轴力',n===8?z[9]:z[3],'N',2],
  [n===8?'牙面法向力合计':'螺母轴向游隙位置',n===8?z[8]:z[12],n===8?'N':'mm',n===8?2:3]]
 rows.forEach(([label,val,unit,prec=2],i)=>{
  let b=$('tiles').children[i]
  if(!b){b=document.createElement('div');b.innerHTML='<small></small><b></b><output></output>';$('tiles').appendChild(b)}
  b.children[0].textContent=label;b.children[1].textContent=fmt(val,prec);b.children[2].textContent=unit
 })
 $('turnjump').classList.toggle('show',n===7||n===8)
 for(let [j,b] of Array.from($('turnjump').querySelectorAll('button')).entries())b.setAttribute('aria-pressed',String(turn-1===j&&n===7))
 if(n!==cur){cur=n;for(let [j,b] of [...$('chapters').children].entries())b.setAttribute('aria-pressed',String(j===n))}
 $('seconds').textContent=t.toFixed(3);$('timeline').value=t
}
let plots={}
function configureCharts(){
 const seekEnd=D.bins+.7
 plots={
  front:['扫描轴力 · N',[D.scan-.25,seekEnd],[[E,3,''+D.span_ms+' ms 均值'],[E,2,'滤后信号']],[[D.brake,'试插'],[D.fall,'入口']],['轻压目标 '+fmt(D.axial)+' N。观察卸载和让位。'],[D.axial,'目标']],
  event:['入槽时轴力 · N',[D.fall-.95,D.fall+1.45],[[E,3,''+D.span_ms+' ms 均值'],[E,8,'腕力报文']],[[D.fall,'让位'],[D.stop,'试插'],[D.bins,'确认']],['前后比较力变化和持续进给。']],
  bins:['编码器进给 · mm',[D.fall-.95,D.fall+1.45],[[E,4,'相对位移']],[[D.fall,'让位'],[D.stop,'试插'],[D.bins,'确认']],['指令和实测可能不同，每格为 0.1 mm。']],
  false:['初次力降 · N',[D.candidate-.85,D.candidate+1.4],[[E,3,''+D.span_ms+' ms 均值'],[E,8,'腕力报文']],[[D.candidate,'首次提示']],['对照编码器，避免把短时力降当作入键。']],
  drag:['解卡时轴扭矩 · N·mm',[D.brake-1.8,D.restart+1.45],[[E,11,'腕部滤后扭矩']],[[D.brake,'试插'],[D.release,'退开'],[D.restart,'复扫']],['观察卸载和重新建立接触时的扭矩。']],
  push:['接触后轴力 · N',[D.t1-.6,Math.max(D.thread,D.calm)+1.65],[[E,2,'入键末段'],[B,3,'后段腕力'],[B,8,'牙面法向合计']],[[D.thread,'首见触牙'],[D.calm,'换抓']],['后段重新去偏，牙面法向合计来自仿真。']],
  depth:['实际轴向位置 · mm',[D.scan,D.end],[[E,6,'本体 · 前段'],[B,5,'本体 · 后段'],[B,6,'螺母基准']],[[D.thread,'触牙'],[D.seat,'止口']],['游隙允许螺母与本体不同步。'],[14.605,'止口']],
  twist:['滤后腕部阻扭 · N·m',[turns[0][2]-.5,D.end],[[B,4,'腕部阻扭']],turns.map((q,j)=>[q[2],''+(j+1)]),['数字表示第几次旋进，含夹指滑移与棘齿波动。']],
  hand:['三指夹持 · N',[0,D.end],[[pre,r=>r[1]+r[2]+r[3],'取件与寻键'],[B,11,'本体和螺母']],[[D.calm,'换抓'],[D.seat,'止口']],['按法向力求和。瞬时失载需查逐步记录。']],
  take:['试提与搬运 · N',[D.hand-1,D.t0],[[pre,1,'第一指'],[pre,2,'第二指'],[pre,3,'第三指']],[[D.proof,'试提']],['手指法向接触载荷，仅用于后验检查。']],
  load:['终段承载 · N',[D.seat-3.5,D.end],[[B,8,'牙面法向合计'],[B,9,'止口法向合计'],[B,11,'手指法向合计']],[[D.seat,'抵实'],[D.end-3,'观察']],['检查末窗止口和牙面是否仍有反力。']],
  rotation:['螺母实转 · °',[turns[0][2]-1,D.end],[[B,7,'相对本体']],turns.map((q,j)=>[q[2],''+(j+1)]),[D.turns+' 次旋进，净转角约 '+fmt(D.angle,1)+'°。']],
  enter:['寻键前后轴力 · N',[D.t0,D.bins+.5],[[E,2,'腕部滤后信号']],[[D.scan,'起扫'],[D.fall,'让位']],['接触后减载，探边定心，再恢复轻压。']]
 }
}
let cache=null,stamp='',area=[0,1]
function plot(){
 const which=kind!=='auto'?kind:cur===0?'hand':cur<3?'take':cur===3?'enter':cur===4?'front':cur===5?'depth':cur===6?(t>D.thread+1.64?'hand':'push'):cur===7?'twist':'load'
 const p=plots[which], [title,[a,b],lines,events,[remark],guide]=p
 range=p[1]
 let state=ctxFor($('plot'));if(!state)return
 let [ctx,w,h]=state
 for(let [el,k] of [['decoy','false'],['side','drag'],['fine','event']])$(el).setAttribute('aria-pressed',String(which===k))
 let label=which+'/'+w+'/'+h
 const left=37,top=24,bottom=26,right=9,W=w-left-right,H=h-bottom-top,xx=s=>left+W*(s-a)/(b-a)
 area=[left,left+W]
 if(label!==stamp){
  stamp=label
  $('charttitle').textContent=title;$('caption').textContent=remark
  $('leg').replaceChildren()
  let unit=title.split('·').pop().trim()
  let dots=lines.map(([series,j,name],k)=>{
    const tag=$('leg').appendChild(document.createElement('span'))
    tag.innerHTML='<i style="--c:'+C[k]+'"></i>'+name
    let l=series.at(a),h=series.at(b),pts=[]
    for(let i=l;i<=h;i++){
      let s=series.v(i)
      if(s<a||s>b)continue
      let value=typeof j==='number'?series.v(i,j):j(series.a.subarray(i*series.s,i*series.s+series.s))
      if(isFinite(value))pts.push([s,value])
    }
    return pts
  })
  let lo=0,hi=guide?guide[0]:0
  for(let pts of dots)for(let [s,v] of pts){lo=Math.min(lo,v);hi=Math.max(hi,v)}
  let span=(hi-lo)||1;hi+=span*.07;lo-=span*.03
  const yy=v=>top+H*(hi-v)/(hi-lo),raw=(hi-lo)/(H<144?3:4)
  let base=10**Math.floor(Math.log10(raw)),step=[1,1.5,2,2.5,3,4,5,7.5,10].map(x=>x*base).find(x=>x>=raw)
  let f=0;while(f<3&&Math.abs(step*10**f-Math.round(step*10**f))>1e-7)f++
  const text=(s,x,y,align='left',color='#556f74')=>{ctx.textAlign=align;ctx.fillStyle=color;ctx.font='12px system-ui, sans-serif';ctx.fillText(s,x,y)}
  const stroke=(x1,y1,x2,y2,col,width=1)=>{ctx.strokeStyle=col;ctx.lineWidth=width;ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke()}
  for(let v=Math.ceil(lo/step)*step;v<=hi+step*1e-5;v+=step){
    text(fmt(v,f),left-7,yy(v)+4,'right');stroke(left,yy(v),left+W,yy(v),grid)
  }
  let count=w>480?5:w>310?4:3
  for(let i=0;i<=count;i++){
   let x=xx(a+(b-a)*i/count),v=a+i*(b-a)/count
   text(fmt(v,b-a<10?1:0)+(i===count?' s':''),x,h-5,i===0?'left':i===count?'right':'center')
  }
  if(guide){
    ctx.setLineDash([4,4]);stroke(left,yy(guide[0]),left+W,yy(guide[0]),'#769193');ctx.setLineDash([])
  }
  let prev=-1
  for(let [s,tag]of events){
   if(s<a || s>b)continue
   let x=xx(s);ctx.setLineDash([2,4]);stroke(x,top-4,x,top+H,'#8c9ea5');ctx.setLineDash([])
   let xt=clamp(x,left+10,left+W-13)
   if(events.length===2&&Math.abs(xx(events[1][0])-xx(events[0][0]))<70){let isRight=s===events[1][0];text(tag,xt+(isRight?4:-4),14,isRight?'left':'right','#496369')}
   else if(xt-prev>(tag.length>1?35:13)){
    text(tag,xt,14,'center','#496369');prev=xt
   }else if(events.length===2&&tag.length>=2){text(tag,xt+6,14,'left','#496369')}
  }
  // For each display column include first and last, plus time-ordered min and max.
  for(let k=dots.length-1;k>=0;k--){
   ctx.beginPath();ctx.strokeStyle=C[k];ctx.lineWidth=k===0?1.85:1.2;ctx.lineJoin='round';ctx.globalAlpha=k===0?1:.77
   let p=dots[k]
   for(let j=0;j<p.length;){
    let first=j,end=j,imin=j,imax=j,base=Math.floor(xx(p[j][0])*2)
    while(j<p.length&&Math.floor(xx(p[j][0])*2)===base){if(p[j][1]>p[imax][1])imax=j;if(p[j][1]<p[imin][1])imin=j;end=j++}
    for(let key of [first,Math.min(imin,imax),Math.max(imin,imax),end])ctx.lineTo(xx(p[key][0]),yy(p[key][1]))
   }
   ctx.stroke();ctx.globalAlpha=1
  }
  cache=ctx.getImageData(0,0,$('plot').width,$('plot').height)
 }else if(cache)ctx.putImageData(cache,0,0)
 if(t>=a&&t<=b){
  let x=xx(t);ctx.beginPath();ctx.moveTo(x,top-5);ctx.lineTo(x,top+H+1)
  ctx.strokeStyle='#18363c';ctx.lineWidth=1.4;ctx.stroke();ctx.fillStyle='#16363c'
  ctx.beginPath();ctx.moveTo(x-4,top-6);ctx.lineTo(x+4,top-6);ctx.lineTo(x,top+1);ctx.fill()
 }
}
function setTime(s){
 let old=axis(t)
 t=clamp(s,0,D.end)
 if(old!==axis(t)&&follow)chooseView(marks[axis(t)][3])
 dirty=true;request()
}
function run(go){
 playing=go;$('play').textContent=go?'Ⅱ　暂停':'▶　播放'
 last=0;if(go){if(t>=D.end-.001)setTime(0);request()}
}
function stopAt(s){run(false);setTime(s)}
function chapter(j){
 follow=true
 kind='auto';$('kind').value=kind
 stopAt(marks[j][1]);chooseView(marks[j][3])
}
function draw(now){
 raf=0
 if(playing){
  if(last){
    setTime(t+clamp((now-last)/1000,0,.4)*speed)
    if(['false','drag','event','bins'].includes(kind) && t>=plots[kind][1][1])$('kind').value=kind='auto'
  }
  last=now
  if(t>=D.end-.0001)run(false)
  request()
 }
 if(dirty){dirty=false;readout();plot();render3d()}
}
function controls(){
 for (const [key,tag,ok] of [['side','drag',D.release>=0],['decoy','false',D.candidate>=0]]){
    if(!ok){ $(key).style.display='none';$('kind').querySelector('option[value="'+tag+'"]').remove() }
 }
 for(let [j,[s,start,name]]of marks.entries()){
  let b=$('chapters').appendChild(document.createElement('button'))
  b.innerHTML=name+'<small>'+chapterTime(s)+'</small>'
  b.onclick=()=>chapter(j)
 }
 turns.forEach((row,j)=>{
  let b=$('turnjump').appendChild(document.createElement('button'))
  b.textContent=(D.reverse.includes(row[0])?'↶ ':'')+(j+1);b.setAttribute('aria-label','第 '+(j+1)+' 次旋进')
  b.onclick=()=>{kind='auto';$('kind').value=kind;stopAt(row[2]);chooseView('cut')}
 })
 for(let b of $('views').children)b.onclick=()=>{follow=false;chooseView(b.dataset.view)}
 $('reset').onclick=()=>chooseView(view)
 $('play').onclick=()=>run(!playing)
 $('all').onclick=()=>{chapter(0);$('speed').value='4';speed=4;run(true)}
 $('speed').onchange=e=>{speed=Number(e.target.value)}
 $('timeline').max=D.end
 $('timeline').oninput=e=>stopAt(+e.target.value)
 $('minus').onclick=()=>stopAt(t-.1);$('plus').onclick=()=>stopAt(t+.1)
 $('kind').onchange=e=>{
  kind=e.target.value
  if(kind!=='auto'){
    const range=plots[kind][1]
    if(t<range[0]||t>range[1])stopAt(kind==='event'?D.fall:range[0]+.02)
  }
  dirty=true;request()
 }
 function snap(k,s,rate){chapter(4);$('kind').value=kind=k;stopAt(s);$('speed').value=String(rate).replace(/^0\./,'.');speed=rate}
 $('fine').onclick=()=>snap('event',D.fall,.125)
 $('side').onclick=()=>snap('drag',D.brake,.5)
 $('decoy').onclick=()=>snap('false',D.candidate,.125)
 let scrubbing=false,chart=$('plot'),windowRange=null
 function pick(e){
  let offset=e.clientX-chart.getBoundingClientRect().left
  let v=(offset-area[0])/(area[1]-area[0])
  stopAt(windowRange[0]+(windowRange[1]-windowRange[0])*clamp(v,0,1))
 }
 chart.onpointerdown=e=>{scrubbing=true;windowRange=range.slice();chart.setPointerCapture(e.pointerId);pick(e)}
 chart.onpointermove=e=>{if(scrubbing)pick(e)}
 chart.onpointerup=chart.onpointercancel=()=>{scrubbing=false}
 window.addEventListener('keydown',e=>{
  if(e.target.closest('select,button,input,summary')||e.metaKey||e.ctrlKey||e.altKey)return
  if(e.code==='Space'){run(!playing);e.preventDefault()}
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){stopAt(t+(e.key==='ArrowRight'?1:-1)*.1);e.preventDefault()}
 })
 document.addEventListener('visibilitychange',()=>{if(document.hidden)run(false)})
 new ResizeObserver(()=>{stamp='';resize()}).observe($('world'))
 new ResizeObserver(()=>{stamp='';dirty=true;request()}).observe($('plot'))
}
async function main(){
 let binary=atob($('raw').textContent.trim()),a=new Uint8Array(binary.length)
 for(let j=0;j<binary.length;j++)a[j]=binary.charCodeAt(j)
 data=await new Response(new Blob([a]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
 Q=new Samples(data,D.q);pre=new Samples(data,D.pre);E=new Samples(data,D.front);B=new Samples(data,D.back);K=new Samples(data,D.keyq)
 try {setupScene()}catch(err){
  failed3d=true;view='key'
  for(let b of $('views').children)if(b.dataset.view!=='key')b.disabled=true
  $('reset').disabled=true
  $('world').parentElement.querySelector('.legend').firstElementChild.textContent='当前环境不支持三维加速，改用端面投影'
 }
 controls();configureCharts();$('kind').value=kind
 $('hash').textContent='后段轨迹 SHA-256  '+D.source
 $('status').hidden=true;$('play').disabled=false
 chooseView('face')
 window.inspectReplay={show:(s,v,k='auto')=>{kind=$('kind').value=k;follow=false;stopAt(s);chooseView(v);draw(performance.now())},available:!failed3d}
}
main().catch(e=>{$('status').textContent='加载失败，请使用支持 WebGL 2 和流式解压的新版浏览器打开。'+String(e);console.error(e)})
