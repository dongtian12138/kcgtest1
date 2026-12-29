import * as THREE from 'three'
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js'
import {RoomEnvironment} from 'three/examples/jsm/environments/RoomEnvironment.js'
import {gunzipSync} from 'fflate'
const el=id=>document.getElementById(id),meta=JSON.parse(el('meta').textContent)
const V=(...arg)=>new THREE.Vector3(...arg),TAU=2*Math.PI,clamp=(x,l,h)=>Math.max(l,Math.min(h,x))
const ink=['#00766e','#ad4c15','#5852ad'],groups=[],boxes=[],scene=new THREE.Scene()
let camera,ctl,engine,buffer,cord,ground,grid,now=0,item,times,poses,series,cameraMode='hand',size=220,actors=true,cabling=true
let playing=false,last=0,raf=0,cursor=0,viewStart=0,viewEnd=0,scrubbing=false,loaded=false
let selectedPeak=null,markers,feet=[],a=0,plateSupport,meshBank=new Map(),motionBank=new Map()
const Q=new THREE.Quaternion(),P=V()
function setup(){
 const data=atob(el('bin').textContent.trim());el('bin').remove()
 const bytes=new Uint8Array(data.length)
 for(let i=0;i<data.length;++i)bytes[i]=data.charCodeAt(i)
 buffer=gunzipSync(bytes).buffer
 engine=new THREE.WebGLRenderer({canvas:el('world'),antialias:true,alpha:false,powerPreference:'high-performance'})
 engine.setPixelRatio(Math.min(window.devicePixelRatio||1,1.65))
 engine.setClearColor('#dfebef')
 engine.toneMapping=THREE.ACESFilmicToneMapping;engine.toneMappingExposure=.95
 camera=new THREE.OrthographicCamera(-110,110,110,-110,.2,9500)
 camera.up.set(0,0,1)
 ctl=new OrbitControls(camera,el('world'));ctl.enableDamping=false;ctl.enablePan=true;ctl.zoomSpeed=1.2;ctl.minZoom=.35;ctl.maxZoom=25
 ctl.addEventListener('change',render)
 const env=new RoomEnvironment(),gen=new THREE.PMREMGenerator(engine)
 scene.environment=gen.fromScene(env,.04).texture;scene.environmentIntensity=.82;gen.dispose();env.dispose()
 scene.add(new THREE.HemisphereLight(0xfffefd,0xa9c0d0,1.24))
 for(let [x,y,z,k]of [[.7,-1,1.4,1.48],[-1,.6,1.1,1.32],[1,.65,-.1,.45]]){
   let l=new THREE.DirectionalLight(0xfffcf8,k);l.position.set(x,y,z);scene.add(l)
 }
 for(let i=0;i<20;i++){let g=new THREE.Group();scene.add(g);groups.push(g)}
 makeRobot()
 for(const part of meta.J.concat(meta.empty)) shape(part,'J')
 for(const part of meta.T)shape(part,'T')
 const standard=(c,m=.12,r=.55)=>new THREE.MeshStandardMaterial({color:c,metalness:m,roughness:r})
 ground=new THREE.Mesh(new THREE.BoxGeometry(810,935,25),standard(0x8faab8,.12,.78))
 scene.add(ground)
 const floor=new THREE.Mesh(new THREE.BoxGeometry(1770,1610,32),standard(0xb5c6d0,.08,.85))
 floor.position.set(285,0,-16.2);scene.add(floor)
 for(let x of [202,888])for(let y of [-410,410]){
  let leg=new THREE.Mesh(new THREE.BoxGeometry(54,54,1),standard(0x5c7888,.28,.55))
  leg.position.set(x,y,0);feet.push(leg);scene.add(leg)
 }
 markers=new THREE.Group();scene.add(markers)
 const sphere=new THREE.SphereGeometry(.85,16,12)
 const ink=new THREE.MeshBasicMaterial({color:0xffc931,depthWrite:false,depthTest:false,toneMapped:false})
 const ring=new THREE.MeshBasicMaterial({color:0x533300,depthTest:false,depthWrite:false,toneMapped:false})
 for(let i=0;i<16;i++){
  const dot=new THREE.Group()
  let outer=new THREE.Mesh(sphere,ring);outer.scale.setScalar(1.32);outer.renderOrder=500
  let inner=new THREE.Mesh(sphere,ink);inner.renderOrder=501
  dot.add(outer,inner);dot.visible=false;markers.add(dot)
 }
 grid=new THREE.GridHelper(800,32,0x7992a1,0xa7bac2);grid.rotation.x=Math.PI/2;grid.material.transparent=true;grid.material.opacity=.74;scene.add(grid)
 // Visual stand, below the fixed receptacle. No contact or force comes from this item.
 plateSupport=new THREE.Mesh(new THREE.CylinderGeometry(22.5,27.,1,72),standard(0x506777,.5,.48))
 plateSupport.rotation.x=Math.PI/2;scene.add(plateSupport)
 el('world').addEventListener('webglcontextlost',()=>{el('loading').hidden=false;el('loading').textContent='图形上下文已中断，请刷新页面。'})
}
function geometry(s){
 let k=s.v[0]
 if(meshBank.has(k))return meshBank.get(k)
 let q=new Uint16Array(buffer,...s.v),v=new Float32Array(q.length)
 for(let i=0;i<q.length;i++)v[i]=s.lo[i%3]+q[i]*s.scale[i%3]
 let f=new (s.wide?Uint32Array:Uint16Array)(buffer,...s.f)
 for(let i=1;i<f.length;i++)f[i]+=f[i-1]
 let g=new THREE.BufferGeometry()
 g.setAttribute('position',new THREE.BufferAttribute(v,3));g.setIndex(new THREE.BufferAttribute(f,1))
 g.computeVertexNormals();g.computeBoundingSphere()
 meshBank.set(k,g);return g
}
function makeRobot(){
 meta.robot.forEach((s,i)=>{
   let c=[0x515b61,0xdd7021,0xdf7827,0x53636f,0xe68526,0x576672,0xe58428,0x354956,0x586a79,0x667d88,0x8c9aa0,0x207b71,0x6e808c,0xb86028,0x6b7a89,0x99a9b5,0x6b62aa][i]
   const mat=new THREE.MeshStandardMaterial({color:c,metalness:i<8?.28:.42,roughness:.42,side:THREE.DoubleSide})
   let m=new THREE.Mesh(geometry(s),mat);m.name=s.name;groups[i].add(m)
 })
}
function shape(s,source){
 const k=s.name,metal=['aluminum','copper','steel','spring'].includes(s.material)
 let c=({'P26_coupling_ring':'#d7d8d1','P26_housing':'#bcc6c9','P26_pin':'#f6b554','P26_mark':'#0c83cc','S20_blue':'#0a89cb','S20_red':'#c33f32'})[k]||s.color
 const mat=new THREE.MeshStandardMaterial({color:c,metalness:metal?.8:.065,roughness:metal?.32:.57,side:THREE.DoubleSide})
 let n=s.instances.length
 let m=n===1?new THREE.Mesh(geometry(s),mat):new THREE.InstancedMesh(geometry(s),mat,n)
 m.name=k
 if(n===1)m.position.set(...s.instances[0])
 else for(let i=0;i<n;i++)m.setMatrixAt(i,new THREE.Matrix4().makeTranslation(...s.instances[i]))
 groups[s.group].add(m)
 boxes.push({m,source,k})
}
function harness(){
 if(cord){groups[17].remove(cord);cord.geometry.dispose();cord.material.dispose()}
 const a=item.anchor_angle*Math.PI/180,points=[]
 for(let k=0;k<=100;k++){
   const s=k*2.5,t=clamp((s-30)/80,0,Math.PI/2),r=80*(1-Math.cos(t))+Math.max(0,s-30-40*Math.PI)
   points.push(V(-r*Math.cos(a),r*Math.sin(a),item.tip+Math.min(30,s)+80*Math.sin(t)))
 }
 cord=new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points),92,5,14,false),new THREE.MeshStandardMaterial({color:'#283941',roughness:.74}))
 groups[17].add(cord)
}
function selectCase(index){
 pause();const prev=item;item=meta.cases[index];el('case').selectedIndex=index
 const n=item.n
 if(!motionBank.has(item.x[0])){
   let d=new Uint32Array(buffer,...item.x),width=18*7
   for(let i=width;i<d.length;i++)d[i]^=d[i-width]
   motionBank.set(item.x[0],new Float32Array(buffer,...item.x))
 }
 poses=motionBank.get(item.x[0])
 series=new Float32Array(buffer,...item.trace)
 times=Float64Array.from({length:n},(_,i)=>series[8*i])
 const t=groups[19];t.position.fromArray(item.socket);t.quaternion.fromArray(item.socket,3)
 const full=['C','TE'].includes(item.id)
 for(const {m,source,k} of boxes){
    m.visible=source===(item.id==='TE'?'T':'J')
    if(k==='P26_pin'||k==='P26_lip_full')m.visible&&=full
    if(k==='P26_lip')m.visible&&=!full
 }
 ground.position.set(545,0,item.table-12.5)
 grid.position.set(545,0,item.table+.01)
 feet.forEach(m=>{m.position.z=(item.table-25)/2;m.scale.z=item.table-25})
 const h=t.position.z-23-item.table
 plateSupport.position.set(t.position.x,t.position.y,item.table+h/2)
 plateSupport.scale.y=h
 const short=item.id==='TE'?'TE M3.1':('J599 · '+item.id)
 el('name').textContent=short
 const ok=item.result==='SEATED_AND_LOADED'
 el('outcome').className=ok?'pass':''
 el('outcome').textContent=ok?'机械保持通过':'未抵实'
 el('detail').textContent='末深 '+item.mm.toFixed(4)+' mm，螺套净转 '+item.turn.toFixed(2)+'°。'+(ok?'撤手后止口保持受力。':'撤手后距台肩约 '+item.depth_gap.toFixed(3)+' mm。')
 el('seat').textContent=item.min_force.toFixed(2)+' N'
 el('pairs').textContent=full?(item.min_pairs+' / 128'):'无针'
 el('steps').textContent=String(item.release_steps)
 el('about').textContent=(full?'满针、基线 4 近端线束。':'无针机械对照，仅加等效牵引。')+'胶料剪切模量 '+item.G.toFixed(1)+' MPa，未实测。'+(item.G<.99?'这是较软材料的独立对照。':'')
 el('step').textContent=item.steps.toLocaleString('en-US')+' 个积分步'
 el('scrub').max=times[n-1]
 el('cord').hidden=!full
 harness();visibility()
 let at=!prev?item.grips[2][1]+.9:now>=prev.settle?item.t-.5:Math.min(now,item.t)
 gotoTime(at,false)
 setCamera(cameraMode)
}
function visibility(){
 for(let i=0;i<17;i++)groups[i].visible=actors
 el('hand').textContent=actors?'隐藏手爪':'显示手爪'
 cord.visible=cabling&&!el('cord').hidden
 el('cord').textContent=cabling?'隐藏线束':'显示线束'
 render()
}
function fit(){
 const b=el('view').getBoundingClientRect(),aspect=b.width/b.height
 const h=size/Math.min(1,aspect)
 camera.left=-h*aspect/2;camera.right=-camera.left;camera.top=h/2;camera.bottom=-h/2;camera.updateProjectionMatrix()
 engine.setSize(b.width,b.height,false)
}
function pivot(){
 let p=groups[17].position.clone()
 if(cameraMode==='room')return V(295,5,495)
 return p.add(V(0,0,cameraMode==='close'?14:67))
}
function setCamera(type){
 cameraMode=type
 size=({close:99,hand:215,room:1330})[type]
 const normal=type==='room'?V(1,-1.65,.94):type==='hand'?V(1,.37,.54):V(1,.39,.28)
 const c=pivot();camera.position.copy(c).addScaledVector(normal.normalize(),2300)
 camera.zoom=1;ctl.target.copy(c);fit();ctl.update()
 document.querySelectorAll('[data-cam]').forEach(a=>a.classList.toggle('on',a.dataset.cam===type));render()
}
function render(){if(loaded&&camera&&engine)engine.render(scene,camera)}
function after(t){
 let l=0,h=item.n-1
 while(l<h){let m=(l+h)>>1;if(times[m]<t)l=m+1;else h=m}
 return l
}
function phase(){
 if(now<item.start.grip)return '靠近托盘'
 if(now<item.start.lift)return '抓持与试提'
 if(now<item.transfer)return '搬运到插座'
 if(now<item.stage)return '寻键与压入'
 if(now<item.first)return '柔顺交接'
 if(now>=item.settle)return '撤手后保持'
 let current=item.grips.findIndex(v=>now<v[1]+v[2])
 if(current<0)return '松指与撤手'
 if(now<item.grips[current][1])return current?'换抓':'首次碰牙'
 return '旋进 '+(current+1)+' / '+item.grips.length
}
function gotoTime(t,follow=true,peakValue=null){
 selectedPeak=peakValue
 markers.children.forEach((m,i)=>{
   const v=selectedPeak?.candidates[i]
   m.visible=!!v;if(v)m.position.fromArray(v)
 })
 const old=pivot();now=clamp(t,times[0],times.at(-1));cursor=after(now)
 const k=Math.max(0,cursor-1)
 a=(now-times[k])/Math.max(1e-10,times[cursor]-times[k])
 for(let j=0;j<18;j++){
   let m=groups[j+1],x=(k*18+j)*7,y=(cursor*18+j)*7
   m.position.fromArray(poses,x).lerp(P.fromArray(poses,y),a)
   m.quaternion.fromArray(poses,x+3).normalize().slerp(Q.fromArray(poses,y+3).normalize(),a)
 }
 if(selectedPeak){
   for(let j=0;j<18;j++){
     groups[j+1].position.fromArray(selectedPeak.q,j*7)
     groups[j+1].quaternion.fromArray(selectedPeak.q,j*7+3).normalize()
   }
 }
 for(let {m,k,source}of boxes){
   if(k==='P26_pin'||k.startsWith('P26_lip')){
    const full=['C','TE'].includes(item.id)
    m.visible=source===(item.id==='TE'?'T':'J')&&
       (k==='P26_lip'?!full:full)&&(!playing||now<item.stage)
   }
 }
 if(follow&&cameraMode!=='room'){
   const v=pivot().sub(old)
   ctl.target.add(v);camera.position.add(v)
 }
 const sample=j=>series[8*k+j]*(1-a)+series[8*cursor+j]*a
 const on=now>=item.transfer
 const g=selectedPeak?.gap??sample(3)
 const f=selectedPeak?.force??Array.from(series.subarray(8*cursor+4,8*cursor+7))
 el('time').textContent=now.toFixed(selectedPeak?5:2)+' / '+item.t.toFixed(1)+' s'
 el('badge').textContent=selectedPeak?'F'+(selectedPeak.lead+1)+' 力峰 · '+phase():phase()
 el('depth').textContent=on?(selectedPeak?.depth??sample(1)).toFixed(3)+' mm':'—'
 el('gap').textContent=on?(g<.0001?'已到台肩':g.toFixed(3)+' mm'):'—'
 const angle=selectedPeak?.spin??sample(2)
 el('spin').textContent=now>=item.stage?(Math.abs(angle)<.005?0:angle).toFixed(2)+'°':'—'
 el('fLabel').textContent=selectedPeak?'同一积分步 · N':'区间峰值 · N'
 el('momentLabel').textContent=selectedPeak?'同一步三指传扭':'三指正向传扭峰值'
 el('moment').textContent=(selectedPeak?.torque??series[8*cursor+7]).toFixed(3)+' N·m'
 for(let i=0;i<3;i++){
  el('force'+i).textContent=f[i].toFixed(2)
  el('rail'+i).style.width=(100*clamp(f[i]/Math.max(...item.measured_peak),0,1))+'%'
 }
 el('res').textContent=selectedPeak?'积分步 '+selectedPeak.dt_ms.toFixed(4)+' ms':'区间 '+((times[cursor]-times[k])*1000).toFixed(1)+' ms'
 el('scrub').value=now
 let which=now>=item.settle?'hold':now>=item.first?'rotate':now>=item.stage?'stage':on?'seek':now>=item.start.grip?'grip':'pickup'
 document.querySelectorAll('[data-pt]').forEach(b=>b.classList.toggle('on',b.dataset.pt===which))
 render();plot()
}
function plot(){
 const canvas=el('plot'),w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(devicePixelRatio||1,2)
 if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr)}
 const g=canvas.getContext('2d');g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,w,h)
 const L=31,R=Math.floor(w)-10,T=12,B=h-25,m=10*Math.ceil(Math.max(...item.measured_peak)/10)
 let range=Math.min(times.at(-1),+el('span').value||times.at(-1))
 if(!scrubbing){viewStart=clamp(now-range/2,0,times.at(-1)-range);viewEnd=viewStart+range}
 const x=t=>L+(t-viewStart)*(R-L)/(viewEnd-viewStart),y=f=>B-f*(B-T)/m
 g.fillStyle='#eaf4f3';g.fillRect(clamp(x(item.stage),L,R),T,clamp(x(item.settle),L,R)-clamp(x(item.stage),L,R),B-T)
 g.font='11px system-ui';g.textAlign='right'
 for(let v=0;v<=m;v+=m>55?20:10){
   g.fillStyle='#58717c';g.fillText(String(v),L-6,y(v)+3)
   g.strokeStyle='#dce6e9';g.beginPath();g.moveTo(L,y(v));g.lineTo(R,y(v));g.stroke()
 }
 g.textAlign='center';g.fillStyle='#486470'
 let n=Math.max(3,Math.floor((R-L)/90))
 for(let i=0;i<=n;i++){
   const t=viewStart+i*(viewEnd-viewStart)/n
   g.textAlign=i===n?'right':i===0?'left':'center';g.fillText(t.toFixed(range<6?2:1),x(t),B+17)
 }
 const lo=after(viewStart),hi=after(viewEnd)
 for(let i=0;i<3;i++){
   g.strokeStyle=ink[i];g.lineWidth=1.18;g.globalAlpha=.9
   let col=-1,peak=0;g.beginPath()
   for(let j=lo;j<=hi;j++){
     let p=Math.floor(x(times[j])),s=series[8*j+i+4]
     if(p!==col){if(col>=0)g.lineTo(col,y(peak));col=p;peak=s}
     else peak=Math.max(peak,s)
   }
   if(col>=0)g.lineTo(col,y(peak))
   g.stroke();g.globalAlpha=1
 }
 g.strokeStyle='#163b47';g.lineWidth=1.35;g.beginPath();g.moveTo(x(now),T-2);g.lineTo(x(now),B+1);g.stroke()
 for(let i=0;i<3;i++){g.fillStyle=ink[i];g.beginPath();g.arc(x(now),y(selectedPeak?.force[i]??series[8*cursor+4+i]),3.1,0,TAU);g.fill()}
}
function pause(){playing=false;last=0;cancelAnimationFrame(raf);el('play').textContent='播放'}
function tick(t){
 if(!playing)return
 if(!last)last=t
 let dt=(t-last)*.001;last=t
 gotoTime(now+Math.min(.12,dt)*Number(el('speed').value))
 if(now>=times.at(-1)-1.e-5)pause();else raf=requestAnimationFrame(tick)
}
function peak(i){
 pause();actors=true;visibility()
 gotoTime(item.peak_t[i],true,item.events[i]);setCamera('close')
 const mark=V(...item.events[i].candidates[0]).sub(groups[17].position)
 mark.z=0;mark.normalize().applyAxisAngle(V(0,0,1),1.49);mark.z=.24
 camera.position.copy(pivot()).addScaledVector(mark.normalize(),2300);ctl.update();render()
}
function events(){
 for(let i=0;i<3;i++){
  let label='F'+(i+1)
  el('legend').insertAdjacentHTML('beforeend','<span class="leg" style="--col:'+ink[i]+'">'+label+'</span>')
  el('fingers').insertAdjacentHTML('beforeend','<button aria-label="定位到 '+label+' 全程峰值" style="--col:'+ink[i]+'" type="button" id="jump'+i+'"><span>'+label+'</span><span class="rail"><i id="rail'+i+'"></i></span><b id="force'+i+'"></b></button>')
  el('jump'+i).onclick=()=>peak(i)
 }
 el('peak').onclick=()=>peak(item.measured_peak.indexOf(Math.max(...item.measured_peak)))
 el('case').onchange=e=>selectCase(e.target.selectedIndex)
 el('home').onclick=()=>setCamera(cameraMode)
 document.querySelectorAll('[data-cam]').forEach(b=>b.onclick=()=>setCamera(b.dataset.cam))
 document.querySelectorAll('[data-pt]').forEach(b=>b.onclick=()=>{
    pause()
    let k=b.dataset.pt,at=({pickup:0,grip:item.start.grip+1.3,seek:item.transfer+Math.min(24,item.stage-item.transfer-1),
       stage:item.stage+.15,rotate:item.grips[0][1]+.9,hold:item.t-.2})[k]
    gotoTime(at,false);setCamera(k==='pickup'?'room':k==='grip'?'hand':'close')
 })
 el('hand').onclick=()=>{actors=!actors;visibility()}
 el('cord').onclick=()=>{cabling=!cabling;visibility()}
 el('play').onclick=()=>{if(playing)return pause();if(now>=times.at(-1)-1.e-4)gotoTime(0);playing=true;el('play').textContent='暂停';raf=requestAnimationFrame(tick)}
 el('scrub').oninput=e=>{pause();gotoTime(+e.target.value)}
 el('span').onchange=plot
 const scrub=e=>gotoTime(viewStart+clamp((e.offsetX-31)/(el('plot').clientWidth-41),0,1)*(viewEnd-viewStart))
 el('plot').onpointerdown=e=>{pause();scrubbing=true;el('plot').setPointerCapture(e.pointerId);scrub(e)}
 el('plot').onpointermove=e=>{if(scrubbing)scrub(e)}
 el('plot').onlostpointercapture=()=>{scrubbing=false;plot()}
 window.addEventListener('resize',()=>{fit();render();plot()})
}
try{
 setup();events();loaded=true;selectCase(0);el('loading').hidden=true
}catch(e){el('loading').textContent='未能载入三维记录。请用支持 WebGL 2 的桌面浏览器打开。'+e.message;console.error(e)}
