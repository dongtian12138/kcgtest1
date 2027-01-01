import * as T from 'three';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';
import {RoomEnvironment} from 'three/examples/jsm/environments/RoomEnvironment.js';
const $=i=>document.getElementById(i), C=window.CAD, data=window.MEASURE;
const txt=(i,x)=>{$(i).textContent=x}, fmt=(x,n=2)=>(Math.abs(x)<.5*10**(-n)?0:x).toFixed(n);
const keys={A:'无针空座',B:'无针带插孔',C:'满针'}, modes={cycle:'配接整程',slope:'三次越坡',bare:'单插头',back:'中段换向',pull:'轴向推拉',insert:'插芯分力',cap:'限扭对照',long:'卸驱保持'};
const views={hero:'外形',work:'台架',faces:'128 孔',exploded:'尾部分解',nut:'螺母',tail:'尾环跟转'};
const RAD=180/Math.PI, pos=(a)=>a*Math.PI/180, clamp=(u,l,h)=>Math.max(l,Math.min(h,u));
const blue='#1769a1',green='#0c8171',red='#c7632b',gold='#bd7317', colors=[blue,green,red,'#7e62a4'];
let tag='A',mode=document.body.dataset.open,view='hero',row=0,n=0,arr=[],series=[],marks=[],quantity='',events=[],plotX={},raw=null,goal=[],used={},rate=1,playing=0,stage0=0,scene,cam,controls,engine,rig={},parts=[],painted=[],wires=[],ready=false,queued=false,rotating=false,settle=0,clip=false,witness=false,hover=0,fallback=false;
let currentBare='-25',sense='CCW',back='spatial',pulled='alone',hold='自由',cap='150',section=0;
const markers=[$('pin0'),$('pin1')], canvas=$('canvas'),plot=$('plot'),ctx=plot.getContext('2d'),centers=C.parts.find(p=>p.id==='S20_collet').xyz;
const allowed=new URLSearchParams(location.hash.slice(1));
if(keys[allowed.get('case')])tag=allowed.get('case');
if(modes[allowed.get('mode')])mode=allowed.get('mode');
if(!modes[mode])mode='cycle';
function mark(b,on){b.classList.toggle('on',on);b.setAttribute('aria-pressed',String(on))}
function active(id,key){for(let b of $(id).querySelectorAll('button'))mark(b,b.dataset.key===String(key))}
function buttons(id,items,key,cb,clear=true){
 const root=$(id);if(clear)root.replaceChildren();
 for(let [k,label]of Object.entries(items)){
  let b=document.createElement('button');b.dataset.key=k;b.textContent=label;mark(b,k===key);b.onclick=()=>cb(k);root.append(b)
 }
}
function link(id,opts){$(id).replaceChildren();for(let [path,label] of opts){let a=document.createElement('a');a.textContent=label;a.href=path;a.target='_blank';a.rel='noopener';$(id).append(a)}}
function elem(o,k,v){const node=document.createElement(k);node.textContent=v;o.append(node);return node}
function form(title,opts,value,select){
 let el=document.createElement('select');el.setAttribute('aria-label',title);
 for(const [k,v]of Object.entries(opts)){let e=elem(el,'option',v);e.value=k}
 el.value=value;el.onchange=()=>select(el.value);$('options').append(el)
}
function next(k,v){stop();tail=false;if(k==='tag'){tag=v;if(tag==='A')back='spatial';}else mode=v;choose(false)}
async function unpack(s){
 const b=atob(s),a=new Uint8Array(b.length);for(let i=0;i<b.length;i++)a[i]=b.charCodeAt(i);
 return new Response(new Blob([a]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer()
}
async function trace(q){
 if(q.rows)return q.rows;
 const f=new Float32Array(await unpack(q.a)),l=data.fields.length;
 if(f.length!==q.n*l)throw Error('trajectory length mismatch')
 return q.rows=Array.from({length:q.n},(_,i)=>Object.fromEntries(data.fields.map((k,j)=>[k,f[i*l+j]])))
}
let tail=false;
let seq=0,quality=true,software=false;
$('quality').onclick=()=>{quality=!quality;mark($('quality'),quality);draw()};
function near(a,x,access=z=>z.t){
 let l=0,r=a.length-1;while(l<r){let m=(l+r)>>1;if(access(a[m])<x)l=m+1;else r=m}
 return l>0&&Math.abs(access(a[l-1])-x)<Math.abs(access(a[l])-x)?l-1:l
}
const bareNow=()=>mode==='bare'||(mode==='pull'&&pulled==='alone');
const depth=()=>mode==='insert', reverse=()=>mode==='slope';
function choosePose(){return bareNow()||mode==='back'||mode==='pull'?'tail':'work'}
function showPins(i){
 if(!ready||view!=='faces'||i<0||i>=128||clip)return;
 const [a,b]=centers[i];$('pin').value=i+1;hover=i;
 txt('pose','第 '+(i+1)+' 孔 · 左为方盘插座，右为直式插头');
 txt('pose2','对接面正视　插座 ('+fmt(a)+', '+fmt(b)+')　插头 ('+fmt(-a)+', '+fmt(b)+') mm');
 for(let j of [0,1]){
  const v=new T.Vector3(j?27-a:a-27,b,j?-14.59:-.72).project(cam),el=markers[j];
  el.hidden=Math.abs(v.x)>.995||Math.abs(v.y)>.99||cam.getWorldDirection(new T.Vector3()).z>-.999999;
  el.style.left=(v.x+1)*50+'%';el.style.top=(1-v.y)*50+'%';
  const w=clamp(canvas.clientHeight/(cam.top-cam.bottom)*cam.zoom*2.2,12,60);el.style.width=el.style.height=w+'px'
 }
}
function point(e){
 if(!ready||view!=='faces'||clip||e.buttons>0||cam.getWorldDirection(new T.Vector3()).z>-.999999)return;
 const r=canvas.getBoundingClientRect(),world=new T.Vector3(2*(e.clientX-r.left)/r.width-1,1-2*(e.clientY-r.top)/r.height,0).unproject(cam);
 let pick=-1,d=1.15;
 centers.forEach(([a,b],i)=>{let u=Math.hypot(27-Math.abs(world.x)-a,world.y-b);if(u<d){d=u;pick=i}});
 if(pick>=0)showPins(pick)
}
canvas.addEventListener('pointermove',point);canvas.addEventListener('pointerup',point);
$('pin').oninput=e=>{const idx=Number(e.target.value);if(idx>=1&&idx<=128&&Number.isInteger(idx))showPins(idx-1)}
$('pin').onchange=e=>{showPins(clamp(Math.round(Number(e.target.value))||1,1,128)-1)}
function tint(g,a){
 let b=new Uint8Array(3*a.length);
 for(let i=0;i<a.length;i++)b.fill(255*(.12+.88*Math.pow(a[i]/255,1.26)),i*3,i*3+3);
 g.setAttribute('color',new T.BufferAttribute(b,3,true))
}
function draw(){
 if(!ready||queued)return;queued=true;
 requestAnimationFrame(()=>{
  queued=false;
  const quick=rotating||playing||!quality;
  for(const p of parts)p.mesh.geometry=quick&&p.lod?p.lod:p.high;
  engine.render(scene,cam);
  if(view==='faces')showPins(hover)
 })
}
function gentle(){rotating=true;clearTimeout(settle);settle=setTimeout(()=>{rotating=false;draw()},175);draw()}
function pen(r,z1,z2,w,angle,group,color){
 const a=new T.Mesh(new T.CylinderGeometry(r,r,z2-z1,16,1,true,angle-w/2,w),new T.MeshBasicMaterial({color,side:T.DoubleSide,toneMapped:false}));
 a.rotation.x=Math.PI/2;a.position.z=(z1+z2)*.5;rig[group].add(a);wires.push({group,mesh:a})
}
async function build(){
 try{
  engine=new T.WebGLRenderer({canvas,antialias:true,alpha:true,powerPreference:'high-performance'});
  const gl=engine.getContext(),infoGL=gl.getExtension('WEBGL_debug_renderer_info');
  const gpu=infoGL?gl.getParameter(infoGL.UNMASKED_RENDERER_WEBGL):'';
  software=/swiftshader|llvmpipe|software renderer|software rasterizer/i.test(gpu);
  quality=!software;mark($('quality'),quality);
  engine.setPixelRatio(Math.min(software?1:1.75,devicePixelRatio));engine.outputColorSpace=T.SRGBColorSpace;engine.toneMapping=T.ACESFilmicToneMapping;engine.toneMappingExposure=1.08;
  scene=new T.Scene();cam=new T.OrthographicCamera(-60,60,38,-38,.1,1100);
  controls=new OrbitControls(cam,canvas);controls.enableDamping=false;controls.zoomSpeed=.87;controls.minZoom=.32;controls.maxZoom=19;controls.screenSpacePanning=true;
  const room=new RoomEnvironment(),pmrem=new T.PMREMGenerator(engine);scene.environment=pmrem.fromScene(room,.023).texture;
  scene.environmentIntensity=.73;pmrem.dispose();room.dispose();
  scene.add(new T.HemisphereLight(0xeffaff,0x8494a6,.88))
  for(let [x,y,z,col,pow]of[[68,125,-60,0xfff4e1,2.05],[-30,28,70,0xcbdcff,1.7],[85,-24,34,0xf1fcff,.68],[-70,30,-135,0xfff7ee,.65]]){
    let l=new T.DirectionalLight(col,pow);l.position.set(x,y,z);scene.add(l)
  }
  for(let id of ['socket','plug','ring']){rig[id]=new T.Group();rig[id].name=id}
  scene.add(rig.plug,rig.socket);rig.plug.add(rig.ring);
  const [buf,lbuf]=await Promise.all([unpack(window.VERTICES),unpack(window.LIGHTSPEED)]);window.VERTICES=window.LIGHTSPEED=null;
  const ao=atob(window.AOLUT);window.AOLUT=null;
  let cursor=0,j0=0;const mt=new T.Matrix4();
  for(let p of C.parts){
    let [v,n,t]=p.a.map(([o,l,k])=>k===5126?new Float32Array(buf,o,l/4):k===5123?new Uint16Array(buf,o,l/2):new Uint32Array(buf,o,l/4));
    const a=new Uint8Array(v.length/3);for(let i=0;i<a.length;i++)a[i]=ao.charCodeAt(cursor++);
    const info=window.SIMPLE[j0++];let lod=null;
    if(info){
     let [x,y,z,lut]=info.map(([o,l],i)=>i===3?new Uint8Array(lbuf,o,l):i===2?new Uint32Array(lbuf,o,l):new Float32Array(lbuf,o,l));
     lod=new T.BufferGeometry();lod.setAttribute('position',new T.BufferAttribute(x,3));lod.setAttribute('normal',new T.BufferAttribute(y,3));lod.setIndex(new T.BufferAttribute(z,1));tint(lod,lut)
    }
    let g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(v,3));g.setAttribute('normal',new T.BufferAttribute(n,3));g.setIndex(new T.BufferAttribute(t,1));g.scale(1000,1000,1000);tint(g,a);
    if(lod){let idx=lod.index.array;
      if(lod.getAttribute("position").count!==lod.getAttribute("color").count||idx.length%3!==0||idx.some(z=>z>=lod.getAttribute("position").count))throw Error('invalid LOD index');
    }
    const [kind,c]=p.material.split(' · '),metal=/aluminum|steel|spring|copper/.test(kind);
    const color=kind==='aluminum'?'#c5c9ce':p.id==='P26_rear_collar'?'#202a30':(c||'#bfc2ca');
    const m=new T.MeshStandardMaterial({color,metalness:metal?.84:.07,roughness:metal?.297:.52,side:T.DoubleSide,vertexColors:true});
    const mesh=new T.InstancedMesh(g,m,p.xyz.length);mesh.name=p.id;
    p.xyz.forEach((xyz,j)=>mesh.setMatrixAt(j,mt.makeTranslation(...xyz)));mesh.instanceMatrix.needsUpdate=true;mesh.computeBoundingSphere();
    rig[p.group].add(mesh);parts.push({...p,mesh,lod,high:g})
  }
  if(cursor!==ao.length||!parts.find(p=>p.id==='P26_rear_collar'&&p.group==='ring'))throw Error('geometry/owner mismatch')
  for(const [name,id,v,t] of window.PRINTS){
    const g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(new Float32Array(await unpack(v)),3));g.setIndex(new T.BufferAttribute(new Uint32Array(await unpack(t)),1));
    const m=new T.MeshBasicMaterial({color:name.endsWith('ink')?'#fcfaf1':'#163348',side:T.DoubleSide,toneMapped:false,polygonOffset:true,polygonOffsetUnits:-1,polygonOffsetFactor:-1});
    const mesh=new T.Mesh(g,m);rig[id].add(mesh);painted.push({group:id,mesh,name})
  }
  window.PRINTS=null;
  // Small, removable paint witnesses. No bearing surface, inertia or contact tag.
  for(let n=0;n<4;n++){
    let angle=n*Math.PI/2+Math.PI/2;
    for(const [r,z1,z2]of [[23.39,16.8,22.21],[22.02,22.26,23.93]]){
      pen(r,z1,z2,n===0?.096:.055,angle,'ring',n===0?'#ff862d':'#07c8ae')
    }
  }
  pen(18.5,24.25,27.8,.080,Math.PI/2,'plug','#2357aa');
  controls.addEventListener('change',gentle);
  ready=true;setView(view,true);setClip(clip);$('loading').hidden=true;$('fallback').hidden=true;
  document.body.dataset.scene='ready'
 }catch(e){
   fallback=true;console.error(e);$('canvas').hidden=true;$('fallback').hidden=false;
   $('loading').textContent='当前浏览器未启用三维显示。台架曲线仍可用，三维文件可用 FreeCAD 或 Blender 打开。';document.body.dataset.scene='fallback'
 }
}
function resize(){
 if(ready){
   const w=Math.max(1,canvas.clientWidth),h=Math.max(1,canvas.clientHeight),r=w/h;
   engine.setSize(w,h,false);
   const layout={hero:[64,39],faces:[56,33],exploded:[77,39],work:bareNow()?[36,34]:[48,38],tail:[34,32],nut:[31,32]};
   const [a,b]=layout[view],z=Math.max(b,a/r)*(r<1.18?1.085:1);
   cam.left=-z*r;cam.right=z*r;cam.top=z;cam.bottom=-z;cam.updateProjectionMatrix();draw()
 }
 if(arr.length)chart()
}
function setView(id,resume=false){
 if(!resume)stop();
 view=id;markers.forEach(el=>el.hidden=true);
 if(['hero','faces'].includes(view)){clip=false;section=0;$('cut').value=0;setClip(false)}
 active('views',id);
 if(ready){
  const target={hero:[2,1,0],faces:[0,0,0],work:[0,0,bareNow()?15:-5],tail:[0,0,(bareNow()?22:11)],nut:[0,0,12],exploded:[0,0,62]}[id];
  let dir={hero:[0,0,170],faces:[0,0,170],exploded:[182,39,-40],work:[139,43,-61],tail:[140,24,64],nut:[80,32,-90]}[id];
  cam.position.set(...dir).add(new T.Vector3(...target));cam.up.set(0,1,0);
  controls.target.set(...target);cam.lookAt(controls.target);controls.update();cam.updateMatrixWorld();
 }
 resize();position();draw()
}
function setClip(on){
 clip=on;mark($('clip'),clip);$('section').hidden=!on;txt('coord',fmt(section,1)+' mm');
 if(ready){engine.clippingPlanes=on?[new T.Plane(new T.Vector3(-1,0,0),section)]:[];draw()}
}
function compass(q){
 let d=$('compass'),c=d.getContext('2d');
 c.clearRect(0,0,172,172);c.save();c.translate(86,86);
 c.fillStyle='#ffffffeb';c.strokeStyle='#d3dfe5';c.lineWidth=2;c.beginPath();c.arc(0,0,84,0,2*Math.PI);c.fill();c.stroke();
 const dash=(r,x,w,alpha,color)=>{c.save();c.rotate(x);c.fillStyle=color;c.fillRect(r,-w/2,alpha,w);c.restore()};
 for(let n=0;n<24;n++)dash(65,n*Math.PI/12,n%6?1.5:3,8,'#a2b6c1')
 for(let n=0;n<2;n++){c.strokeStyle=n?'#1a252f':'#90a0a9';c.lineWidth=11;c.beginPath();c.arc(0,0,n?40:54,0,Math.PI*2);c.stroke()}
 for(let i=0;i<4;i++)dash(33,q.spin+i*Math.PI/2,i===0?9:5,27,i===0?'#ff862d':'#25d5b8');
 dash(13,0,4,15,'#2266b2');c.fillStyle='#2266b2';c.beginPath();c.arc(0,0,6,0,2*Math.PI);c.fill();c.restore()
}
const regions={P26_housing:0,P26_shield:0,P26_shield_ring:0,P26_coupling_ring:44,P26_mark:44,P26_rear_stop:62,P26_snap_ring:82,P26_rear_collar:101};
function position(){
 if(!arr.length)return;
 const q=arr[row],live=['work','tail'].includes(view),single=bareNow(),sub=depth(),activeMark=witness&&live&&!sub;
 const note={hero:['外形对照','直式插头与方盘插座','为看清两端面调整了朝向与间距。点“台架”或播放即可查看运动。'],faces:['25-35 · N 键','128 孔对位','左为插座，右为插头。移动指针或输入孔号。'],exploded:['轴向分解','后止推机构 · 工程重建','默认视角从右至左为插头壳体、螺母、后止推环、开口挡圈和黑尾环。'],nut:['旋转部件','连接螺母与随动黑尾环','旋转视图可看内侧三头工作螺纹、直纹和宽槽。']};
 $('bore').hidden=view!=='faces';$('compass').hidden=!activeMark;$('meter').hidden=!live||sub;
 if(!live){
  const [a,b,c]=note[view];txt('badge',a);txt('pose',b);txt('pose2',c);
 } else {
  txt('badge',sub?'插芯测力检具':single?'单插头 · 本体固定':view==='tail'?'尾部跟踪':'台架轨迹');
  const global=mode==='cycle'&&tail?'偏移 '+fmt(Math.hypot(q.tx,q.ty))+' mm':mode==='slope'?'距紧端 '+fmt((arr[0].ang-q.ang)*RAD,2)+'°':mode==='back'?'反向 '+fmt((arr[0].ang-q.ang)*RAD,2)+'°':single?'螺母转角 '+fmt((q.spin-arr[0].spin)*RAD,1)+'°':'本体插深 '+fmt(q.d,3)+' mm';
  txt('pose',global+(single||sub?'':mode==='cycle'&&tail?'　轴向投影 '+fmt(q.d,3)+' mm':'　螺母基准进深 '+fmt(q.d-q.x,3)+' mm'));
  txt('pose2',mode==='cycle'&&tail?'自由拔出。视野随横向间距缩放，零件尺寸与相对位置取自同一时刻。':sub?'隐藏外壳与螺母，显示插芯参考形状。曲线来自独立直推检具。':activeMark?'橙线与青线随螺母、黑环一起转，蓝线固定在本体上。右下为电缆端视图。':single?'固定本体，撤去插座。图上方可开关标记线。':'轴向位置由接触求解。切换“尾环跟转”可看螺母相对本体的运动。');
  const x=clamp(q.x/1.05*100,0,100)+'%';$('actual').style.width=x;$('actual').style.setProperty('--p',x);
  $('limit').style.width=Math.max(0,q.h/1.05*100)+'%';txt('xval','相对后移 '+fmt(q.x,3)+' mm');
  if(activeMark)compass(q)
 }
 txt('orient',view==='faces'?'指向孔位 · 滚轮放大':view==='exploded'?'分解距离仅供查看':'拖动旋转 · 滚轮缩放 · 右键平移');
 if(!ready)return;
 for(const g of Object.values(rig)){g.position.set(0,0,0);g.quaternion.identity()}
 if(live){
  rig.plug.position.set(q.tx,q.ty,-q.d);rig.plug.quaternion.set(q.qx,q.qy,q.qz,q.qw).normalize();
  rig.ring.position.z=q.x;rig.ring.rotation.z=-q.spin;
  if(mode==='cycle'&&tail&&view==='work'){
   const middle=new T.Vector3(q.tx/2,q.ty/2,-q.d/2),delta=middle.clone().sub(controls.target);
   const d=Math.hypot(q.tx,q.ty,q.d),w=cam.right-cam.left,h=cam.top-cam.bottom;
   cam.position.add(delta);controls.target.copy(middle);
   cam.zoom=Math.min(1,Math.min(w,h)/(d+72));cam.updateProjectionMatrix();cam.updateMatrixWorld()
  }
 }else if(view==='faces'){
  rig.socket.position.x=-27;rig.plug.position.x=27;rig.plug.rotation.y=Math.PI
 }else if(view==='hero'){
  rig.plug.position.set(-20.8,-4,8);rig.plug.rotation.set(pos(17),pos(-151),0,'XYZ');
  rig.socket.position.set(24,1,11.2);rig.socket.rotation.set(pos(-20),pos(-29),pos(-5),'ZYX')
 }
 for(const p of parts){
  let vis=view==='nut'?p.group==='ring':view==='exploded'?Object.hasOwn(regions,p.id):live&&single?p.group!=='socket':true;
  if(live&&sub)vis=p.group!=='ring'&&!/housing|snap_ring|rear_stop|shield_ring|blue|red/.test(p.id);
  p.mesh.visible=vis&&p.keys.includes(tag);
  p.mesh.position.z=view==='exploded'?(regions[p.id]||0):0
 }
 for(let m of painted){
  m.mesh.visible=(view==='nut'?m.group==='ring':view==='exploded'?m.group==='ring':(!live||!single||m.group!=='socket'))&&(!live||!sub||m.name.endsWith('ink'));
  m.mesh.position.z=view==='exploded'?44:0
 }
 for(let m of wires)m.mesh.visible=activeMark;
 draw()
}
$('clip').onclick=()=>{if(view==='hero'||view==='faces')setView('work');if(!clip){section=0;$('cut').value=0}setClip(!clip)};
$('cut').oninput=e=>{section=Number(e.target.value);setClip(true)}
$('stamp').onclick=()=>{if(!['tail','work'].includes(view)){setView('tail');witness=true}else witness=!witness;mark($('stamp'),witness);position()}
$('reset').onclick=()=>{setClip(false);setView(view)};
function stop(){if(playing)cancelAnimationFrame(playing);playing=0;txt('go','▶ 播放');draw()}
function selectRow(i,follow=true){
 if(!arr.length)return;
 if(follow&&!['work','tail'].includes(view))setView(choosePose(),true);
 row=clamp(i,0,n-1);$('scrub').value=arr[row].t;
 update();position();chart()
}
function play(){
 if(playing){stop();return}
 if(row>=n-1)row=0;
 if(!['work','tail'].includes(view))setView(choosePose(),true)
 let begin=arr[row].t,t=performance.now();txt('go','Ⅱ 暂停')
 const tick=now=>{
   let elapsed=begin+(now-t)*rate/1000;
   selectRow(elapsed>=arr[n-1].t?n-1:near(arr,elapsed));
   if(row===n-1)stop();else playing=requestAnimationFrame(tick)
 };playing=requestAnimationFrame(tick)
}
$('go').onclick=play;$('speed').onchange=e=>{let a=playing;stop();rate=+e.target.value;if(a)play()};
$('scrub').oninput=e=>{stop();selectRow(near(arr,+e.target.value))};
function event(name,time,aux=''){events.push([name,near(arr,time),aux])}
function showEvents(){
 const p=$('events');p.replaceChildren();
 for(let [name,j,label]of events){let b=elem(p,'button',name);b.dataset.key=j;b.title=label||name;b.onclick=()=>{stop();selectRow(j);if(label)txt('spot',label)}}
}
const families={
 guide:['口沿与导向','N',[['导向与口沿合计',q=>q.axial]]],
 tilt:['本体倾角','°',[['本体倾角',q=>RAD*Math.acos(clamp(1-2*(q.qx*q.qx+q.qy*q.qy),-1,1))]]],
 offaxis:['横向偏移','mm',[['横向',q=>Math.hypot(q.tx,q.ty)]]],
 input:['驱动扭矩','N·m',[['外驱',q=>q.m]]],
 torques:['分项反矩','N·m',[['牙面',q=>-q.mt],['挡肩',q=>-q.mf],['后坡',q=>-q.mb]]],
 compression:['轴向载荷','N',[['密封',q=>q.seal],['插针',q=>q.pins],['屏蔽簧',q=>q.shield]]],
 bearing:['止推受力','N',[['前肩',q=>q.front],['后侧',q=>q.back],['后坡法向',q=>q.cam]]],
 detent:['后坡法向','N',[['坡面载荷',q=>q.cam]]],
 degree:['反向转角','°',[['螺母相对插座',q=>RAD*(arr[0].ang-q.ang)]]],
 unwind:['驱动与后坡','N·m',[['旋松驱动',q=>-q.m],['后坡反矩',q=>q.mb]]],
 seating:['接触与保持','N',[['螺纹法向',q=>q.thread],['止口',q=>q.seat]]],
 height:['相对后移','mm',[['螺母对本体',q=>q.x]]],
 travel:['分别后退','mm',[['螺母',q=>arr[0].d-arr[0].x-q.d+q.x],['本体',q=>arr[0].d-q.d]]],
 speed:['实际角速度','rad/s',[['转速',q=>q.w]]],
 drive:['推拉力','N',[['轴向指令',q=>q.axial]]],
 insert:['插芯合力','N',[['全部',q=>q.axial],['密封',q=>q.seal],['针簧',q=>q.pins]]],
 seal:['密封拆分','N',[['周边',q=>q.mt],['孔周',q=>q.mf]]],
 inload:['屏蔽簧与针簧','N',[['屏蔽簧',q=>q.shield],['针簧',q=>q.pins]]],
 insertion:['插深','mm',[['本体插深',q=>q.d],['螺母基准',q=>q.d-q.x]]],
 turn:['转过角度','°',[['转角绝对值',q=>Math.abs(RAD*(q.spin-arr[0].spin))]]],
 pins:['接触对数','对',[['针簧',q=>q.pairs]]]
};
function qty(keys,reset=true){
 let input=$('quantity');input.replaceChildren();for(let k of keys)elem(input,'option',families[k][0]).value=k
 if(reset||!keys.includes(quantity))quantity=keys[0];
 input.value=quantity;metric()
}
function metric(){
 const [_,unit,labels]=families[quantity];
 series=labels.map(([label,f],j)=>({label,unit,f,values:arr.map(f),color:colors[j]}));
 let v=series.map(s=>s.values).flat(),lo=Math.min(0,...v),hi=Math.max(0,...v);
 if(hi-lo<1e-6){lo=-.001;hi=.001}
 const step=(hi-lo)/3,k=10**Math.floor(Math.log10(step)),dr=[1,1.5,2,2.5,3,4,5,6,7.5,8,10].find(s=>s>=step/k-1e-9)*k;
 const lower=Math.floor(lo/dr+1e-6)*dr,upper=Math.max(lower+dr,Math.ceil(hi/dr-1e-6)*dr);
 plotX={lower,upper,dr};
 let root=$('legend');root.replaceChildren();
 for(let s of series){
  let el=elem(root,'span','');let dot=elem(el,'i','');dot.className='dot';dot.style.background=s.color;el.append(s.label)
 }
 elem(root,'span',unit);
 chart()
}
$('quantity').onchange=e=>{quantity=e.target.value;metric();update()}
function chart(){
 if(!series.length||!arr.length)return;
 const w=plot.clientWidth,h=plot.clientHeight,pr=Math.min(2,devicePixelRatio);
 if(!w||!h)return;
 if(plot.width!==Math.round(w*pr)||plot.height!==Math.round(h*pr)){plot.width=Math.round(w*pr);plot.height=Math.round(h*pr)}
 ctx.setTransform(pr,0,0,pr,0,0);ctx.clearRect(0,0,w,h);
 let {lower,upper,dr}=plotX;const round=dr<.01?4:dr<.1?3:dr<1?2:dr%1!==0?1:0;
 let L=round>=3?52:42,R=w-13,T=17,B=h-27,tot=arr[n-1].t-arr[0].t;
 const X=q=>L+(q.t-arr[0].t)/tot*(R-L),Y=y=>T+(B-T)*(upper-y)/(upper-lower);
 Object.assign(plotX,{L,R});
 function line(x,y,u,v,c,width=1,dots=[]){ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);ctx.strokeStyle=c;ctx.lineWidth=width;ctx.setLineDash(dots);ctx.stroke();ctx.setLineDash([])}
 ctx.font='11px system-ui';ctx.textBaseline='middle';ctx.textAlign='right';
 const num=y=>Number(fmt(y,round)).toString();
 for(let y=lower;y<=upper+dr*.001;y+=dr){line(L,Y(y),R,Y(y),Math.abs(y)<1e-7?'#afc5d0':'#e2e9ed');ctx.fillStyle='#647c8b';ctx.fillText(num(y),L-7,Y(y))}
 let ticks=w<420?4:5,base=arr[0].t;
 for(let i=0;i<=ticks;i++){const x=L+(R-L)*i/ticks;let z=base+i*tot/ticks;
  ctx.textAlign=i===0?'left':i===ticks?'right':'center';ctx.fillStyle='#587381';
  let label=Number(fmt(z+(depth()?6:0),tot<4.9?2:1)).toString();if(i===ticks)label+=depth()?' mm':' s';
  ctx.fillText(label,x,B+17)
 }
 for(let [j,k,label]of marks){
  let x=X(arr[j]);let u=Math.max(X(arr[k]),x+2.5);
  ctx.fillStyle='#e7b0693d';ctx.fillRect(x,T,u-x,B-T);ctx.fillStyle='#985122';ctx.textAlign='center';ctx.fillText(label,clamp(.5*(u+x),L+9,R-9),7)
 }
 ctx.lineJoin='round';ctx.lineCap='round';
 for(let s of [...series].reverse()){
   ctx.strokeStyle=s.color;ctx.lineWidth=1.7;ctx.beginPath();
   for(let j=0;j<n;j++){const x=X(arr[j]),y=Y(s.values[j]);j?ctx.lineTo(x,y):ctx.moveTo(x,y)}ctx.stroke()
 }
 let x=X(arr[row]);line(x,T,x,B,'#123e53',1,[3,3]);
 for(let s of series){ctx.beginPath();ctx.arc(x,Y(s.values[row]),3.7,0,2*Math.PI);ctx.fillStyle=s.color;ctx.fill();ctx.strokeStyle='#fff';ctx.lineWidth=1.6;ctx.stroke()}
}
function pointer(e){
 if(!arr.length)return;
 const x=e.clientX-plot.getBoundingClientRect().left,f=clamp((x-plotX.L)/(plotX.R-plotX.L),0,1);
 stop();selectRow(near(arr,arr[0].t+f*(arr[n-1].t-arr[0].t)))
}
plot.onpointerdown=e=>{plot.setPointerCapture(e.pointerId);pointer(e)}
plot.onpointermove=e=>{if(e.buttons||plot.hasPointerCapture(e.pointerId))pointer(e)}
plot.onkeydown=e=>{if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();stop();selectRow(row+(e.key==='ArrowLeft'?-1:1)*(e.shiftKey?10:1))}}
function numbers(list){
 const cells=$('nums').children;
 if(cells.length!==3){for(let i=0;i<3;i++){let cell=elem($('nums'),'div','');elem(cell,'small','');elem(cell,'b','')}}
 list.forEach(([k,x,p=2],i)=>{const c=cells[i].children;if(c[0].textContent!==k)c[0].textContent=k;c[1].textContent=fmt(x,p)})
}
function update(){
 const q=arr[row],ang=(arr[0].ang-q.ang)*RAD,sep=q.d-q.x;
 txt('time',depth()?fmt(q.d,3)+' mm':fmt(q.t,3)+' s');
 active('events',row);
 if(mode==='slope')numbers([['起松角 °',ang,2],['后坡法向 N',q.cam,1],['松向驱动 N·m',-q.m,3]]);
 else if(mode==='cycle'&&tail)numbers([['倾角 °',families.tilt[2][0][1](q)],['横移 mm',Math.hypot(q.tx,q.ty)],['口沿与导向 N',q.axial,3]]);
 else if(mode==='cycle')numbers([['驱动 N·m',q.m,3],['插深 mm',q.d,3],['止口力 N',q.seat,1]]);
 else if(mode==='insert')numbers([['直推合力 N',q.axial,2],['两处密封 N',q.seal,2],['配对数',q.pairs,0]]);
 else if(mode==='long')numbers([['外驱 N·m',q.m,3],['止口力 N',q.seat,1],['牙面法向 N',q.thread,1]]);
 else if(mode==='cap')numbers([['驱动 N·m',q.m,3],['止口力 N',q.seat,1],['配对数',q.pairs,0]]);
 else if(mode==='bare')numbers([['驱动 N·m',q.m,4],['转过 °',Math.abs(ang),1],['后坡法向 N',q.cam,1]]);
 else if(mode==='pull')numbers([['相对后移 mm',q.x,3],['推拉力 N',q.axial,0],['牙面法向 N',q.thread,1]]);
 else numbers([['反向 °',ang,2],['螺母退 mm',arr[0].d-arr[0].x-sep,4],['本体退 mm',arr[0].d-q.d,5]]);
 txt('spot',series.map(z=>z.label+' '+fmt(z.values[row],z.unit==='N·m'||z.unit==='mm'?4:z.unit==='对'?0:2)).join('　')+' '+series[0].unit)
}
function title(a,b,c){txt('kicker',a);txt('title',b);txt('intro',c)}
function notes(a,b,c,d,e){
 txt('call',a);txt('what',b);txt('describe',c);txt('specific',d);txt('compare',e)
}
const loaded='三维台架 · 从电缆端看顺时针为正';
function setFiles(){
 const q='总装/J599 '+keys[tag],l=tag+'_7680';
 link('files',[['step','STEP'],['FCStd','FreeCAD'],['glb','GLB'],['blend','Blender']].map(([f,n])=>[q+'.'+f,n+' ↗']));
 link('more',[['验证/三维/'+l+'.csv','三维轨迹'],['验证/三维/'+l+'_读数.json','逐步统计']])
 link('sources',[['验证/同轴/'+tag+'_同轴.json','同轴统计'],['验证/同轴/步长/整程.csv','步长比较']]);
 $('fallback').src='视图/渲染/'+(tag==='C'?'满针外形':'样件外形')+'.png';
}
function loadTag(){
 let p=data.mass.variants[tag],m=data.mass.cad;
 return '插头 '+fmt(m[p.plug].mass_g)+' g，插座 '+fmt(m[p.socket].mass_g)+' g。估算不含线束。'+({A:'实物对应两端空孔，孔内仍保留密封和卡夹。',B:'仅插座装入金属插孔，插头仍无针。',C:'装有 128 对金属接触件。'})[tag]
}
async function choose(first=false){
 const call=++seq;
 stop();active('variants',tag);active('modes',mode);$('options').replaceChildren();
 let set=data[tag],s=set.s,c=set.cx,track=set.main,candidate=null,quant=[],start=0,stops=[];
 if(tag!=='A'&&back==='spatial')back='free';
 if(tag!=='C')cap='150';
 if(mode==='cycle'&&tail)track=set.extra;
 if(mode==='bare')track=data.bare[currentBare+'N_'+sense];
 if(mode==='back')track=set.gap[back];
 if(mode==='pull')track=set.gap[pulled];
 if(mode==='insert')track=set.insert;
 if(mode==='cap')track=set.limits[cap];
 if(mode==='long'){
  if(!set.longHold[hold])hold='自由';
  track=set.longHold[hold]
 }
 candidate=await trace(track);if(call!==seq)return;
 $('stamp').disabled=mode==='insert';$('options').hidden=true;
 let q=candidate;
 if(mode==='slope'){
  const a=near(q,5.254-1/7680),b=near(q,s.last_thread_step/7680+1/7680);q=q.slice(a,b+1)
 }
 if(mode==='back'&&back!=='spatial')q=q.slice(0,near(q,10.03)+1);
 if(mode==='pull'&&pulled!=='alone')q=q.slice(near(q,10.03)).map(o=>({...o,t:o.t-10.03}));
 arr=q;row=0;n=arr.length;series=[];marks=[];events=[];raw=track;
 setFiles();const x=s.loaded_rear;const occurrences=x.map(o=>fmt(o.from_deg,1)+'°').join('、');
 if(mode==='cycle'){
  $('options').hidden=false;buttons('options',{main:'主台架至中心越口',tail:'越口后的原驱动'},tail?'tail':'main',x=>{tail=x==='tail';choose()})
 }
 if(mode==='cycle'&&tail){
  const r=track.stats;
  title('同一状态续算 · 无手指或线束','端面越过后还会再接触吗','继续原来的 7 列外驱输入。横移和倾角会随拔力增大，远离轴线后，轴向位置不能单独表示啮合。');
  event('中心越口',q[0].t);
  if(r.first_clear_ms!=null)event('包络分离',q[0].t+r.first_clear_ms*.001);
  if(r.inlet_first_s!=null)event('口沿接触',r.inlet_first_s);
  event('反力峰',q.reduce((a,b)=>a.axial>b.axial?a:b).t);
  event('末端',q[n-1].t);
  notes(r.final_clear?'原驱动继续约 '+fmt(r.first_clear_ms,1)+' ms 后，外形包络首次确认分离。之后插头处于无夹持的自由运动。':'此分支尚不能确认完全分离。继续无夹持拔出后，螺母前口又碰到外牙，独立口沿法向峰为 '+fmt(r.inlet_force_peak_N,2)+' N。','为何继续算','旧台架在两个基准中心越过插座端面时结束。倾斜下中心越口与整个边缘离开插座发生在不同时间。','适用边界','自由拔出用于发现可能的再次接触。极端翻转后的轨迹没有夹手、线束或支承，不能代表人手撤离。');
  link('more',[['验证/退出/'+tag+'_7680_原驱动.csv','余段读数'],['验证/退出/'+tag+'_7680_末段表面.csv','表面抽检']]);link('sources',[['验证/空间边界/几何分离.csv','分离对照']]);
  quant=tag==='C'?['guide','tilt','offaxis']:['offaxis','tilt','guide'];
 } else if(mode==='cycle'){
  title(tag==='A'?'样件配置 · 8 自由度台架':loaded,'旋入、抵肩与反向退出','起点已完成导向。弹性手柄旋入、预紧、卸驱保持，再反向退出。拖动曲线或点下方事件查看对应姿态。');
  event('首次碰牙',(s.first_thread_step+1)/7680);event('抵肩前峰',q.slice(0,near(arr,s.first_stop_s)).reduce((a,b)=>a.m>b.m?a:b).t);event('抵肩',s.first_stop_s);
  event('预紧峰',q.reduce((a,b)=>a.m>b.m?a:b).t);event('卸驱保持',4.976);event('起松',5.254);event('最后牙力',(s.last_thread_step+1)/7680);event(s.exited?'中心越口':'试验末',q[n-1].t);
  notes('抵肩前的驱动峰为 '+fmt(s.preseat_Nm,3)+' N·m。抵肩后手柄继续加载才达到 '+fmt(s.after_stop_Nm,3)+' N·m，后一个值取决于给定的预紧量。','配置 '+tag+' · '+keys[tag],loadTag(),'两种解法对照','同轴台架抵肩前峰为 '+fmt(c.preseat_peak_Nm,3)+' N·m。三维台架卸驱 0.23 s 内最低止口力 '+fmt(s.min_hold_shoulder_N,1)+' N，'+s.min_hold_pairs+' 对金属针孔保持接触。'+(s.exited?'点击“越口后的原驱动”查看外缘是否分离。':'结束时仍有插深。'));
  quant=['input','torques','compression','seating','insertion','height','speed','pins'];
 } else if(mode==='slope'){
  title('从预紧后的起松位置计角','旋松时的后坡接触','浅橙色是后坡实际承载的时间窗。选下方角度跳到每一坡驱动峰，切换“实际角速度”查看同一时段的减速。');
  event('起松',arr[0].t);
  if(tag==='A')event('胶唇回拉',s.lip_return.time_s);
  x.forEach((o,i)=>{marks.push([near(q,o.start_s),near(q,o.end_s),String(i+1)]);event(fmt(o.from_deg,1)+'° 入坡',o.start_s);event('峰 '+(i+1),o.start_s+(o.peak_step-o.first_step)/7680)});
  event('末次牙力',q[n-1].t);
  notes('三维配接中有 '+x.length+' 处受载坡，入口在 '+occurrences+'。首卡以样件 100°–110° 定相。旋松驱动同时克服牙面、止推和插芯阻力。','峰值如何产生','三处驱动峰分别为 '+x.map(y=>fmt(y.peak_drive_Nm,3)).join('、')+' N·m。'+(tag==='C'?'前两坡仍有针簧夹紧，第三坡时针已退出。':'后坡法向和驱动峰的时刻未必相同。')+' 最后牙力在 '+fmt(s.last_thread_deg,2)+'°。','受载坡数与减速次数','按低于 0.0775 rad/s 持续至少 10 ms 计，三维共 '+s.unwind_low.length+' 段，其中 '+s.unwind_low.filter(p=>p.on_ramp).length+' 段与坡重叠。同轴三坡最长减速依次为 '+c.loaded_reverse_ramps.map(y=>fmt(y.longest_slow_ms,1)).join('、')+' ms。此门限未经手感标定。');
  quant=['unwind','detent','speed','height','compression','bearing','seating','torques'];start=near(q,x[0]? (x[0].peak_step+1)/7680:5.254);
 } else if(mode==='bare'){
  const r=track.stats,peaks=r.torque_peaks_deg;
  $('options').hidden=false;
  form('轴向载荷',{'+0':'无轴向力','+5':'轻推 5 N','-3':'轻拉 3 N','-25':'重拉 25 N'},currentBare,x=>{currentBare=x;choose()});
  buttons('options',{CW:'顺时针',CCW:'逆时针'},sense,x=>{sense=x;choose()},false);
  title('单插头专用检具 · 15 360 Hz','向后拉时，每圈有几次减速','固定本体，完全移走插座。取稳定转过的一整圈，屏蔽簧、螺纹和插芯均不承受来自插座的力。');
  event('开始',0);
  const xkey=o=>Math.abs(o.spin)*RAD;
  peaks.forEach((v,i)=>{let u=near(q,v,xkey);let p=near(q,v+3,xkey);marks.push([u,p,String(i+1)]);event('第 '+(i+1)+' 峰',q[u].t)});
  event('一圈',q[n-1].t);
  notes('当前一圈出现 '+r.events+' 次近停。驱动绝对峰 '+fmt(r.drive_peak_Nm,4)+' N·m，接触反矩绝对峰 '+fmt(r.reaction_peak_Nm,4)+' N·m。两者受惯性影响，分别列出。','载荷与游隙','轻推时前肩承载。轻拉和重拉时后面承载。空载检具的螺母位于游隙中间，省略了未标定的底摩擦和微弱回弹。','四次与三次','单插头持续重拉每 90° 越过一个后坡。配接旋松初期螺母仍在换边，后面尚未承载。第三坡后工作螺纹退出，下一坡不计入配接行程。');
  link('more',[['验证/单插头三维/'+currentBare+'N_'+sense+'_15360.csv','本圈轨迹'],['验证/单插头三维/汇总.csv','双向比较']]);
  link('sources',[['验证/同轴/单插头/双向整圈.csv','同轴整圈'],['验证/同轴/T2至T7.csv','附件对照']]);
  quant=['input','speed','height','detent','turn'];
 } else if(mode==='back'){
  $('options').hidden=false;
  const spatial=back==='spatial',free=back==='free';
  buttons('options',{...(tag==='A'?{spatial:'三维 · 自由'}:{}),free:'同轴 · 自由',fixed:'同轴 · 固定本体'},back,x=>{back=x;choose()})
  const end=q[n-1],turn=RAD*(q[0].ang-end.ang),D=q[0].d-end.d,nut=D-q[0].x+end.x;
  let initial=spatial?track.stats.start_after_touch_deg:set.gap.init,L=set.gap.inputs;
  title('起点 · 碰牙后 '+fmt(initial,2)+'°','换向后，螺母与本体各走多少','先反向施加 0.25 N·m 约 30 ms，再给 '+fmt(L.small_Nm,5)+' N·m 持续 10 s。外驱带转动阻尼，指令与实际输入可有差别。')
  const time=spatial?track.stats.pulse_s:.03;
  event('起点',0);event('脉冲末',time);event('0.5 s',.5);event('1 s',1);event('小扭矩 2.25 s',2.25+time);event('满 10 s',q[n-1].t);
  const a=RAD*(q[0].ang-q[near(q,time)].ang);
  notes('短脉冲转过 '+fmt(a,2)+'°，随后再转 '+fmt(turn-a,2)+'°，共 '+fmt(turn,2)+'°。螺母轴向退 '+fmt(nut,4)+' mm，本体退 '+fmt(D,5)+' mm。','空程怎样形成','先从一个牙侧换到另一侧，再让螺母沿螺纹走完本体游隙。平段名义 0.19064 mm 牙侧差加 1.05 mm 轴隙，按 7.62 mm 导程折合 58.61°。','小扭矩的含义','约 '+fmt(L.damper_budget_Nm,5)+' N·m 用于覆盖检具在给定速度下的阻尼。手感没有经过扭矩仪标定。固定本体和允许本体沿轴移动的结果可以不同。');
  link('more',spatial?[['验证/三维换向/实牙换向.json','三维换向统计'],['验证/三维换向/实牙换向.csv','三维轨迹']]:[['验证/同轴/换向/分段.csv','同轴分段']]);
  link('sources',[['换向游隙.html','拖动看间隙'],['验证/几何/工作牙侧STEP间隔.csv','牙侧间隙'],['验证/同轴/中段/换向.csv','12.5 mm 处反拧']]);
  quant=['travel','degree','height','input','seating'];
 } else if(mode==='pull'){
  $('options').hidden=false;let only=pulled==='alone';
  buttons('options',{alone:'单插头',free:'配接 · 本体自由',fixed:'配接 · 本体固定'},pulled,x=>{pulled=x;choose()});
  title('同轴台架 · 128 kHz 基本步',only?'单插头交替推拉':'小扭矩 10 秒后再推拉','每秒切换 +35 N 推入与 −35 N 拉出，持续 10 s。'+(only?'本体固定，未配接插座。':'换向脉冲和小扭矩阶段已结束。推拉时继续施加原小扭矩，10 s 后仅撤轴向力。'));
  event('推 1',.999);event('拉 1',1.999);event('推 3',4.999);event('拉 3',5.999);event('推 5',8.999);event('拉 5',9.999);if(!only)event('撤轴力后',q[n-1].t);
  const entry=track.stages.find(s=>s.stage==='推拉');
  const body=entry?.body_mm??(q[0].d-q[near(q,10)].d);
  let test=q.filter(z=>z.t<=10.0001),span=Math.max(...test.map(a=>a.x))-Math.min(...test.map(a=>a.x));
  notes('推拉段内本体净退 '+fmt(body,4)+' mm。曲线抽样的螺母相对后移范围约 '+fmt(span,3)+' mm，含接触压缩。稳态位置请看每秒末值。','位置读法','正向力表示向插合端推，负向力表示向电缆端拉。相对后移是螺母相对插头本体的位移，不能用整个插头的后退量代替。','为什么会不同','插座与螺母仍啮合时，牙侧会限制纯轴向运动。推拉可能伴随螺母回转，也可能带动本体。瞬时冲击对加载上升时间与步长敏感。');
  link('more',[['验证/同轴/换向/推拉.csv','各秒末值'],['验证/同轴/换向/分段.csv','阶段合计']]);link('sources',[['验证/同轴/换向/推拉冲击步长.csv','加载与步长']]);
  quant=['height','drive','travel','turn','seating'];
 } else if(mode==='insert'){
  const d=set.insSummary;
  title('独立检具 · 恒速 1 mm/s','密封、屏蔽簧与插针','横轴为插深。读数取各深度的充分滑动包络，固定本体朝向，没有螺纹和止推面。不能把直推力直接换算为手拧扭矩。');
  for(let [label,z]of [['屏蔽簧入口',8.966],['插针参考',11.771],['孔周接触',14.589],['周边密封',14.605],['止口',15.0114]])if(tag==='C'||label!=='插针参考')event(label,z-6);
  if(tag==='C')event('针力峰',d.peak_mm-6);
  notes('止口处周边密封 '+fmt(d.end_table_annulus,2)+' N，孔周合计 '+fmt(d.end_table_lip,2)+' N，屏蔽簧 '+fmt(d.end_shield_N,2)+' N，针簧 '+fmt(d.end_pin_N,2)+' N。','为何没有针仍有阻力','两侧绝缘体和孔周胶唇仍会压缩。B 的插座内装有金属插孔，会限制相对一侧胶唇的变形。','力的可信度','这些结果来自假定材料、尺寸和配合的有限元及接触计算。三种配置复用同一周边密封。硬度、润滑、唇形和无针卸载回拉仍缺样件标定。');
  link('more',[['验证/插芯/'+tag+'_插芯.csv','力与插深'],['验证/插芯/'+tag+'_插芯.json','复核记录']]);
  link('sources',[['材料/局部回线/局部换向检具.html','看胶唇变形历史'],['验证/同轴/材料/材料.csv','材料对照']]);
  quant=['insert','seal','inload','pins'];start=n-1;
 } else if(mode==='long'){
  let r=track.stats;
  const opts={自由:'原驱动',...(set.longHold['150']?{'150':'限至 1.50 N·m'}:{})};
  $('options').hidden=false;buttons('options',opts,hold,k=>{hold=k;choose()});
  title('独立分支 · 来自 4 s 存档','完全卸驱后，再看两秒','延续旋入状态，4.854 s 起取消驱动、外加轴力及驱动阻尼。保留重力和连接器内部接触，观察到 6.854 s。');
  event('同一起点',4);event('开始观察',4.854);event('0.23 s',5.084);event('0.5 s',5.354);event('1 s',5.854);event('2 s',6.854);
  marks.push([near(q,4.854),near(q,5.084),'原窗']);start=n-1;
  notes((r.keeps_metal_contact?'止口持续接触。':'未在整个窗口维持止口接触。')+'前 0.23 秒最低 '+fmt(r.window_min_N,2)+' N，延长到两秒的最低值 '+fmt(r.whole_min_N,2)+' N。','检查对象','止口受力指插头、插座壳体抵住后的轴向正压力。螺纹已承力或针孔有接触时，止口仍可能未闭合。','这两秒意味着什么','观察窗内螺母净转 '+fmt(r.sleeve_angle_change_deg,4)+'°，本体净进 '+fmt(r.unload_drift_mm*1000,3)+' μm。这里没有线束和手指。振动、耐久和长期防松需要另行验证。');
  link('more',[['验证/长保持/'+tag+'_'+hold+'.csv','保持段读数'],['验证/长保持/'+tag+'_'+hold+'.json','保持统计']]);link('sources',[['验证/同驱动对照/保持两秒.csv','全部保持对照']]);
  quant=['seating','input','torques','height','compression','pins'];
 } else if(mode==='cap'){
  let r=track.stats;
  if(tag==='C'){
   $('options').hidden=false;buttons('options',{'150':'1.500 N·m',参考:'0.878 N·m'},cap,x=>{cap=x;choose()})
  }
  title('从 4 s 状态续算 · 只限制外驱','限扭后的止口保持','沿用原驱动与接触状态，正向峰值限制为 '+fmt(r.cap_Nm,4)+' N·m。4.854–5.084 s 完全卸驱，检查止口、牙面与针孔接触。');
  event('4 s 存档',4);event('最大插深',q.reduce((a,b)=>a.d>b.d?a:b).t);event('开始卸驱保持',4.854);event('保持末',5.084);
  start=near(q,4.98);marks.push([near(q,4.854),near(q,5.084),'保持']);
  notes((r.held?'保持窗内止口持续承载。':'没有满足止口保持条件。')+'最大插深 '+fmt(r.max_depth_mm,4)+' mm，卸驱最低止口力 '+fmt(r.min_stop_N,2)+' N，最少在接 '+fmt(r.min_pairs,0)+' 对。','与三指的关系','0.8784 N·m 取自旧抓持记录的 100 ms 参考值。这里用作理想外驱上限，不能当作机械手额定扭矩，也没有替代机器人闭环试验。','合格与否如何判定','表中只检查台架卸驱后的机械保持。机械手完整装配还要经历抓取、寻键、换抓、松开、撤手和保持。');
  link('more',[['验证/限扭/'+tag+'_'+cap+'.csv','限扭记录'],['验证/抓持/理想传矩参考.csv','三指力矩换算']]);link('sources',[['验证/同轴/末段/同起点外驱.csv','同轴限扭对照']]);
  quant=['input','seating','insertion','height','pins'];
 }
 $('scrub').min=q[0].t;$('scrub').max=q[n-1].t;
 witness=['slope','bare','back','pull'].includes(mode);mark($('stamp'),witness);
 rate=(mode==='slope'||mode==='back')?.5:mode==='pull'?2:1;$('speed').value=rate;
 showEvents();qty(quant);
 let v=first&&mode==='cycle'?'hero':choosePose();
 if(first&&views[allowed.get('view')])v=allowed.get('view');
 setView(v);selectRow(start,false);
 $('loading').hidden=ready;
 document.body.dataset.test=tag+'_'+mode;
}
function on(err){console.error(err);$('loading').hidden=false;txt('loading','无法载入本地数据。请先解压完整目录，并使用支持 WebGL 2 与 gzip 的浏览器。')}
async function startup(){
 buttons('variants',{A:'A　无针空座',B:'B　无针带插孔',C:'C　满针'},tag,k=>next('tag',k));
 buttons('modes',modes,mode,k=>next('mode',k));
 buttons('views',views,view,k=>{if(k==='tail'&&!depth()){witness=true;mark($('stamp'),true)}setView(k)});
 window.addEventListener('resize',resize);
 new ResizeObserver(resize).observe($('stage'));new ResizeObserver(()=>chart()).observe(plot);
 window.addEventListener('unhandledrejection',e=>on(e.reason));
 await choose(true);await build();
 // Inspect only rendered states. Independent offline QA reads these transforms.
 window.j599Frame=()=>{
   if(!ready)return {ready:false};
   scene.updateMatrixWorld(true);
   let obj=Object.fromEntries(parts.filter(p=>['P26_rear_collar','P26_coupling_ring','P26_rear_stop','P26_housing','P26_snap_ring','S20_housing'].includes(p.id)).map(p=>[p.id,{group:p.group,visible:p.mesh.visible,matrix:[...p.mesh.matrixWorld.elements]}]));
   return {ready,tag,mode,view,clip,mark:witness,playing:!!playing,q:arr[row],row,n,objects:obj,scene:engine.info.render.triangles}
 }
}
startup().catch(on)
