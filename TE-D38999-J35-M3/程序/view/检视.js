import * as THREE from "three";
import {OrbitControls} from "three/examples/jsm/controls/OrbitControls.js";
import {gunzipSync} from "fflate";
const el=id=>document.getElementById(id),clamp=(v,a,b)=>Math.max(a,Math.min(v,b))
const rad=Math.PI/180,TAU=2*Math.PI
const meta=JSON.parse(el('meta').textContent),spec=meta.config,S=spec.shell,L=spec.ratchet
const canvas=el('screen'),stage=el('stage')
const rend=new THREE.WebGLRenderer({canvas,antialias:true,alpha:true,stencil:true,powerPreference:"high-performance",preserveDrawingBuffer:true})
rend.localClippingEnabled=true
rend.setPixelRatio(Math.min(window.devicePixelRatio,2))
rend.toneMapping=THREE.ACESFilmicToneMapping
rend.toneMappingExposure=.90
const scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera(31,1,1.1,2200)
const orbit=new OrbitControls(camera,canvas)
camera.up.set(0,1,0)
orbit.enableDamping=false;orbit.enablePan=true;orbit.minDistance=8;orbit.maxDistance=620;orbit.rotateSpeed=.75
orbit.addEventListener('change',request)
const root=new THREE.Group(),left=new THREE.Group(),right=new THREE.Group()
scene.add(root);root.add(left,right)
const DARK=matchMedia('(prefers-color-scheme: dark)')
function studio(){
 const w=640,h=320,f=new Float32Array(w*h*4)
 const lights=[[.48,.84,.22,.02,2.5,1.03,.89,.73],[-.6,.49,-.54,.047,2.36,.78,.9,1.18],[1,-.26,.04,.055,1.20,1,.9,.78]]
 for(let i=0;i<h;i++){
  const a=(i/(h-1)-.5)*Math.PI
  for(let j=0;j<w;j++){
   let b=(j/(w-1)-.5)*TAU,x=Math.cos(a)*Math.cos(b),z=Math.cos(a)*Math.sin(b),y=Math.sin(a)
   let v=.055+.20*Math.max(y,0)+.15*Math.max(-y,0)
   v+=.21*Math.exp(-Math.pow((y+.58)*4,2))
   let c=[v*.99,v,v*1.03]
   for(let [u,v,k,s,t,r,g,b]of lights){
     let r0=Math.max(0,1-(x*u+y*v+z*k)/Math.hypot(u,v,k))
     let m=t*Math.exp(-r0/s)
     c[0]+=r*m;c[1]+=g*m;c[2]+=b*m
   }
   const stripe=(d,w)=>1/(1+Math.pow(d/w,12))
   let edge=(x<0?3.85:2.9)*stripe(y-.62,.11)*stripe(z+.01,.96)
   edge+=2.80*stripe(x+.14,.16)*stripe(z-.83,.51)
   edge+=1.34*stripe(x-.4,.19)*stripe(z+.82,.42)
   edge+=2.7*stripe(y+.09,.044)*stripe(z,.75)*(x<0?.95:.35)
   let dark=.96-.92*stripe(y-.18,.18)*stripe(z-.02,.58)-.42*stripe(x,.13)*stripe(z+.92,.35)
   const t=(i*w+j)*4
   for(let k=0;k<3;k++)f[t+k]=Math.max(.025,c[k]*dark+edge)
   f[t+3]=1.
  }
 }
 let mat=new THREE.DataTexture(f,w,h,THREE.RGBAFormat,THREE.FloatType)
 mat.mapping=THREE.EquirectangularReflectionMapping;mat.needsUpdate=true
 const generator=new THREE.PMREMGenerator(rend)
 scene.environment=generator.fromEquirectangular(mat).texture
 generator.dispose();mat.dispose()
 scene.environmentIntensity=1.03
 const main=new THREE.DirectionalLight(0xfffaea,1.08);main.position.set(48,100,44);scene.add(main)
 const cold=new THREE.DirectionalLight(0xe1f4ff,.89);cold.position.set(-65,25,-76);scene.add(cold)
 const flank=new THREE.DirectionalLight(0xfffffe,.55);flank.position.set(25,-21,57);scene.add(flank)
 scene.add(new THREE.HemisphereLight(0xeaf6ff,0xd8cfbd,.32))
}
function metalTint(key){
 if(key.endsWith('_leaf'))return '#bb683e'
 if(key.endsWith('_hood'))return '#92a8b7'
 if(key.endsWith('_sleeve'))return '#ae8658'
 return '#ecb346'
}
const section=new THREE.Plane(new THREE.Vector3(-1,0,0),0)
function shade(m,ao){
 let color=m.paint,rough=.49,metalness=.03
 if(m.kind=='aluminum'){color='#cccac3';rough=.236;metalness=.944}
 if(m.kind=='steel'){rough=.27;metalness=.88}
 if(m.kind=='copper'){rough=.375;metalness=.72}
 if(m.name.endsWith('_grommet')){color='#21765e';rough=.78}
 if(m.name.endsWith('_mark')||m.name=='S20_blue'){rough=.38;color='#297299';metalness=.23}
 if(m.name=='P26_keeper'){color='#82786c';rough=.34;metalness=.78}
 if(m.name=='P26_blades'){color='#edb662';rough=.30;metalness=.74}
 if(m.aux&&m.kind!='seal'){color=metalTint(m.name);rough=.28;metalness=.68}
 if(m.name=='S20_red'){color='#bd1934';rough=.41}
 if(m.art)return new THREE.MeshBasicMaterial({color,side:THREE.DoubleSide,toneMapped:false,polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-1})
 return new THREE.MeshStandardMaterial({color,metalness,roughness:rough,vertexColors:ao,side:THREE.FrontSide})
}
const items=[],byName=new Map()
function bytes64(t){
 if(Uint8Array.fromBase64)return Uint8Array.fromBase64(t)
 let q=atob(t),a=new Uint8Array(q.length)
 for(let j=0;j<q.length;j++)a[j]=q.charCodeAt(j)
 return a
}
function field(buf,k){
 if(!k)return null
 return {...k,ix:new Uint16Array(buf,...k.ix),dv:new Int16Array(buf,...k.v),undo:k.v_out?new Int16Array(buf,...k.v_out):null,vec:k.direction?new Int16Array(buf,...k.direction):null,sel:k.active?new Uint8Array(buf,...k.active):null}
}
function cavityShade(n,v,index,ambient){
 let z=Math.abs(v[index*3+2]),r=Math.hypot(v[index*3],v[index*3+1])
 if(n.endsWith('_grommet')){
  const d=(n.startsWith('P')?30.31:30.72)-z
  return d<.002?Math.min(1,ambient+.16):d<.13?.56:d<.28?.14:d<.9?.032:.014
 }
 if(n=='S20_face'&&z>.82)return .32*ambient
 if(n.endsWith('_housing')&&r>18.43)return .72+.28*ambient
 return ambient
}
function read(){
 const raw=gunzipSync(bytes64(el('mesh').textContent.trim())),buf=raw.buffer;el('mesh').remove()
 meta.rig.cycle.a=new Float32Array(buf,...meta.rig.cycle.t)
 meta.blade.motion=new Int16Array(buf,...meta.blade.delta)
 meta.blade.law=new Float32Array(buf,...meta.blade.duty)
 meta.rig.pins.arr=new Float32Array(buf,...meta.rig.pins.v)
 for(const p of meta.parts){
  let a=new Int16Array(buf,...p.v),v=new Float32Array(a.length)
  for(let i=0;i<a.length;i++)v[i]=a[i]/p.k
  let w=new Int32Array(buf,...p.f), ix=v.length/3<65535?new Uint16Array(w.length):new Uint32Array(w.length)
  for(let i=0,j=0;i<w.length;i++){j+=w[i];ix[i]=j}
  const geometry=new THREE.BufferGeometry()
  geometry.setAttribute('position',new THREE.BufferAttribute(v,3))
  geometry.setIndex(new THREE.BufferAttribute(ix,1))
  geometry.computeVertexNormals()
  if(p.ao){
    let a=new Uint8Array(buf,...p.ao),c=new Uint8Array(3*a.length)
    const f=p.name=='P26_moving'||p.name=='P26_blades'||p.name=='P26_fixed'?.43:.28
    for(let i=0;i<a.length;i++)c[i*3]=c[i*3+1]=c[i*3+2]=Math.round(255*cavityShade(p.name,v,i,f+(1-f)*a[i]/255))
    geometry.setAttribute('color',new THREE.BufferAttribute(c,3,true))
  }
  const mat=shade(p,Boolean(p.ao)),n=p.xyz.length
  const obj=n>1?new THREE.InstancedMesh(geometry,mat,n):new THREE.Mesh(geometry,mat)
  if(n>1)for(let i=0;i<n;i++)obj.setMatrixAt(i,new THREE.Matrix4().makeTranslation(...p.xyz[i]))
  obj.name=p.name
  let base=(p.field||p.name=='P26_blades'||p.name=='P26_shield'||p.name.endsWith('_leaf'))?v.slice():null
  const entry={obj,p,mat,base,original:mat.color.clone(),regular:field(buf,p.field),optional:field(buf,p.alternate),caps:[]}
  items.push(entry);byName.set(p.name,entry)
  ;(p.group=='socket'?right:left).add(obj)
 }
}
function cutGroups(it,yes){
 const {obj,mat,p}=it
 if(yes&&!p.art&&!it.caps.length&&p.kind!='ink'){
  const grp=new THREE.Group(),order=10+items.indexOf(it)*3
  grp.renderOrder=order
  for(let side of [THREE.BackSide,THREE.FrontSide]){
    let op=side===THREE.BackSide?THREE.IncrementWrapStencilOp:THREE.DecrementWrapStencilOp
    const stencil=new THREE.MeshBasicMaterial({depthWrite:false,depthTest:false,colorWrite:false,side,
      stencilWrite:true,stencilFunc:THREE.AlwaysStencilFunc,stencilFail:op,stencilZFail:op,stencilZPass:op,clippingPlanes:[section]})
    const m=obj.isInstancedMesh?new THREE.InstancedMesh(obj.geometry,stencil,obj.count):new THREE.Mesh(obj.geometry,stencil)
    if(obj.isInstancedMesh)m.instanceMatrix=obj.instanceMatrix
    m.frustumCulled=false;m.renderOrder=order
    obj.add(m);it.caps.push(m)
  }
  let col=({'aluminum':'#b3b8b7','insulator':'#92b6a2','copper':'#b38155','steel':'#849ca7','polymer':'#556662','seal':'#49a579'})[p.material||p.kind]||p.paint
  if(p.name=='S20_housing')col='#7e98a5'
  if(p.name=='P26_housing')col='#bcb4a7'
  if(p.name=='P26_coupling_ring')col='#dbd6c9'
  if(p.name=='S20_face'||p.name=='cell_face')col='#414c57'
  if(p.name=='P26_lip'||p.name=='cell_lip')col='#34a379'
  if(p.name=='S20_gasket')col='#416555'
  if(p.aux&&p.kind!='seal')col=metalTint(p.name)
  if(p.name=='P26_blades')col='#d7843d'; if(p.name=='P26_keeper')col='#7e6c57'
  const cm=new THREE.MeshBasicMaterial({color:col,side:THREE.DoubleSide,stencilWrite:true,stencilRef:0,stencilFunc:THREE.NotEqualStencilFunc,
   stencilFail:THREE.ReplaceStencilOp,stencilZFail:THREE.ReplaceStencilOp,stencilZPass:THREE.ReplaceStencilOp,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1})
  const patch=new THREE.Mesh(new THREE.PlaneGeometry(230,180),cm)
  patch.rotation.y=Math.PI*.5;patch.renderOrder=order+1;patch.frustumCulled=false
  it.patchColor=cm.color.clone();it.cm=cm;patch.onAfterRender=render=>render.clearStencil()
  scene.add(patch);it.caps.push(patch)
 }
 for(const m of it.caps)m.visible=yes&&obj.visible
 mat.clippingPlanes=yes?[section]:[]
 obj.renderOrder=512
}
function deform(it,depth,psi,dy){
 const {base,obj,p,regular,optional}=it
 if(!base)return
 const a=obj.geometry.getAttribute('position'),v=a.array
 let field=state.metal&&optional?optional:regular
 v.set(base)
 if(p.name.endsWith('_leaf')&&state.metal===2){
   const vals=terminalState(depth),z=meta.rig.pins.stations
   for(let i=0;i<v.length;i+=3){
     let h=-v[i+2],k=1
     while(k<z.length-1&&h>z[k])k++
     const x=clamp((h-z[k-1])/(z[k]-z[k-1]),0,1)
     // Two formed leaves. Displacement is along the slit normal.
     // The FE ports carry millimetres of Cartesian travel, not strain.
     v[i]+=Math.sign(v[i])*(vals[2+k]*(1-x)+vals[3+k]*x)
   }
 }else if(field&&depth>field.start){
   const {ix,pts,sel,vec}=field
   const out=state.mode=='cell'&&state.out&&field.undo
   const dv=out?field.undo:field.dv,d=out?field.d_out:field.d
   let i=1;while(i<d.length-1&&d[i]<depth)i++
   const k=clamp((depth-d[i-1])/(d[i]-d[i-1]),0,1)
   let side=p.group=='socket'?-1:1
   for(let j=0,l=0;j<a.count;j++,l+=3){
      if(sel&&!sel[j])continue
      const u=((i-1)*pts+ix[j])*2,w=u+2*pts
      let dr=(dv[u]*(1-k)+dv[w]*k)*.0001
      if(vec){v[l]+=dr*vec[2*j]/32000;v[l+1]+=dr*vec[2*j+1]/32000}
      else{dr/=Math.max(.01,Math.hypot(v[l],v[l+1]));v[l]*=1+dr;v[l+1]*=1+dr}
      v[l+2]+=side*(dv[u+1]*(1-k)+dv[w+1]*k)*.0001
   }
 }else if(p.name=='P26_blades'){
    const h=meta.blade,step=(h.levels-1)/h.travel
    const bands=dy.map(d=>{const x=clamp(d*step,0,h.levels-1),l=Math.min(h.levels-2,Math.floor(x));return [l,x-l]})
    const stride=h.vertex*2,b=h.motion
    for(let j=0,k=0;j<v.length;j+=3,k+=2){
       const [m,x]=bands[+(v[j+2]>h.seam)],i=stride*m+k
       v[j]+=.0001*(b[i]*(1-x)+b[i+stride]*x)
       v[j+1]+=.0001*(b[i+1]*(1-x)+b[i+stride+1]*x)
    }
 }else if(p.name=='P26_shield'&&depth>7.55){
   for(let j=0;j<v.length;j+=3){
     const dist=depth-v[j+2],r=Math.hypot(v[j],v[j+1])
     const R=S.Rsocket+Math.max(0,S.entry_chamfer-dist)
     const g=Math.min(1,(R-.014)/r)
     v[j]*=g;v[j+1]*=g
   }
 }
 a.needsUpdate=true
 if(!p.name.includes('_seal_support'))obj.geometry.computeVertexNormals()
}
function terminalState(dep){
 const g=meta.rig.pins,k=clamp((dep-g.start)/g.step,0,g.n-1),a=Math.min(Math.floor(k),g.n-2)
 return Array.from({length:g.width},(_,i)=>g.arr[a*g.width+i]*(1-k+a)+g.arr[(a+1)*g.width+i]*(k-a))
}
const d0=S.shoulder-spec.thread.lead,origin=meta.stopAngle,degTooth=360/L.count
const posToT=d=>d<d0?.4*(d+18)/(d0+18):.4+.6*(d-d0)/spec.thread.lead
const tToPos=x=>x<.4?-18+(d0+18)*x/.4:d0+(x-.4)*spec.thread.lead/.6
const travelText=x=>x.toFixed(2)+' mm'
const bright=new THREE.Color('#22bde3')
function choose(name){
 if(state.part===name)name=null
 state.part=name
 for(let {p,mat,original,cm,patchColor}of items){
   if(cm)cm.color.copy(p.name===name?bright:patchColor)
   mat.color.copy(original)
   if(mat.emissive)mat.emissive.setHex(0)
   if(name&&(p.name===name||name=='P26_coupling_ring'&&gripNames.includes(p.name))){
     mat.color.lerp(bright,.65)
     if(mat.emissive)mat.emissive.copy(bright).multiplyScalar(.14)
   }
 }
 el('pick').hidden=!name
 if(name)el('pick').textContent=byName.get(name).p.label+'　×'
 for(const b of el('parts').children)b.classList.toggle('on',b.dataset.obj===name)
 request()
}
const partsColors={'P26_keeper':'#82786c','P26_blades':'#d68742','P26_housing':'#8598a3','P26_pin':metalTint('pin'),'S20_hood':metalTint('S20_hood'),'S20_leaf':metalTint('S20_leaf'),'P26_moving':'#cb894b','P26_fixed':'#405952','P26_wave':'#98a5ab','P26_shield':'#c5984c','S20_gasket':'#426453','P26_lip':'#319266','P26_coupling_ring':'#bbb5a5','S20_housing':'#999487'}
function list(names){
 const div=el('parts');div.replaceChildren()
 for(let key of names){
   let b=document.createElement('button'),o=byName.get(key)
   b.dataset.obj=key;b.append(document.createElement('i'),document.createTextNode(o.p.label));b.firstChild.style.background=partsColors[key]||o.p.paint
   b.onclick=()=>choose(key);div.appendChild(b)
 }
 div.hidden=!names.length
}
let queued=false
function request(){
 if(queued)return;queued=true
 requestAnimationFrame(()=>{queued=false;rend.render(scene,camera)})
}
function resize(reset=true){
 let w=Math.max(20,stage.clientWidth),h=Math.max(20,stage.clientHeight)
 rend.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix()
 if(reset)homing()
 request()
}
function readout(value,unit){el('value').innerHTML='<b>'+value+'</b> '+unit}
function metrics(values){
 const d=el('metrics');d.hidden=!values.length
 d.innerHTML=values.map(([k,v])=>'<div class="subrow" style="min-height:26px"><span>'+k+'</span><span>'+v+'</span></div>').join('')
}
const C=spec.contact,cycle=meta.rig.cycle,deg=360/L.count
const gripNames=['P26_coupling_ring','P26_mark']
const state={metal:2,mode:'pair',depth:12.8,part:null,spread:.78,out:false,active:0,t0:0,progress:.5,turn:.07,front:true,keeper:false}
const notes={
 pair:['同轴对接','插头与方盘插座','同一组五键对正后，三头右旋螺纹带动螺套推进。红色带被遮住时仍可能存在金属台肩间隙。','旋转查看八个铣平面。实物细滚花未在原厂图模中标明。台架页显示计算轨迹。'],
 cut:['轴向剖面','从接口看内部','查看螺纹啮合、接地簧、夹簧与胶件。点选零件可查名称。','两片弹簧的止退构型来自 DEUTSCH 专利图例。接地簧在剖面中仅作局部让位显示。'],
 cell:['22D 单孔剖面','针尖如何推开夹簧','金色为插针，红铜色为夹簧，灰蓝色为保护套筒。只显示一个配合孔位。','胶件剪切模量取 1 MPa。反力正向指向插头退出方向。两条路径分别从分离和完全压合时开始。'],
 lock:['双排齿与弹片','一排到峰，另一排入谷','三组双片弹簧随螺套旋转，每片的凸起压住一排齿。前后错开半齿，交替产生阻力。此视图隐藏保持环和螺套。','每排 45 齿来自专利图 3 的周向统计。结构、齿数、预紧和材料尚未得到该料号的拆检验证。'],
 rear:['对接面','128 对接触件','插头和插座均装好 128 个 22D 接触件。前后观察时要注意横向镜像。','端子细节使用可互配压接端子的参考范围。尾部在出线处截止，暂未连接线束。'],
 parts:['分解视图','螺套里面的零件','连接螺套由三条肋带动保持环，保持环窗口装有三组双片弹簧。壳体上两排错齿与主键保持固定。','仅按功能分件展开。分解距离仅供观察，未定义实际拆解工艺。'],
 rig:['整圈台架','旋紧、撤力、旋松','外部驱动通过有限刚度加载。实际计算螺套转角、相对游隙和插头轴向运动。驱动卸载后观察保持反力。','同轴、1 g、满针。曲线是每毫秒的平均力矩。独立检具不含机械臂、手指或线束。']
}
const order=Object.keys(notes)
const kit=['P26_housing','P26_blades','P26_keeper','P26_coupling_ring']
function sample(frac){
 const i=Math.round(clamp(frac,0,1)*(cycle.n-1))*cycle.fields.length
 return Object.fromEntries(cycle.fields.map((k,j)=>[k,cycle.a[i+j]]))
}
function gear(theta){
 const b=meta.blade,phase=(theta*L.count/TAU%1+1)%1
 const f=phase*(b.n-1),j=Math.min(b.n-2,Math.floor(f)),k=f-j
 return Array.from({length:8},(_,i)=>b.law[8*j+i]*(1-k)+b.law[8*(j+1)+i]*k)
}
function plot(){
 const side=state.mode=='lock'
 if(!side&&state.mode!='rig')return
 const c=el('lines'),w=c.clientWidth,h=c.clientHeight
 if(!w||!h)return
 c.width=2*w;c.height=2*h
 const ctx=c.getContext('2d');ctx.scale(2,2)
 const css=getComputedStyle(document.documentElement),varc=s=>css.getPropertyValue('--'+s).trim(),gold=DARK.matches?'#ffb76a':'#ad540d'
 const left=33,x=t=>left+(w-left-9)*t,y=v=>h-21-(h-31)*(v-(side?0:-1.4))/(side?.44:4.)
 ctx.fillStyle=varc('sub');ctx.font='11px Arial, sans-serif';ctx.textAlign='right'
 for(let i of side?[0,.2,.4]:[-1,0,1,2]){
   ctx.beginPath();ctx.strokeStyle=i?varc('line'):varc('rail');ctx.lineWidth=i?.7:1.2;ctx.moveTo(left,y(i));ctx.lineTo(w-9,y(i));ctx.stroke()
   ctx.fillText(String(i),left-5,y(i)+3)
 }
 for(let i=0;i<5;i++){
   ctx.textAlign=i==0?'left':i==4?'right':'center'
   ctx.fillText(side?String(i*deg/4)+'°':(cycle.duration*i/4).toFixed(1)+(i==4?' s':''),x(i/4),h-4)
 }
 const dots=[]
 const span=side?state.turn:state.progress
 for(let row=0;row<(side?2:1);row++){
   const n=side?meta.blade.n:cycle.n
   const color=row==0?varc('blue'):gold
   const line=i=>side?meta.blade.law[i*8+1+row]:cycle.a[cycle.fields.length*i+4]*.001
   ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=side?1.7:1.04
   for(let i=0;i<n;i++)ctx.lineTo(x(i/(n-1)),y(line(i)))
   ctx.stroke();dots.push([color,x(span),y(line(Math.round(span*(n-1))))])
 }
 ctx.beginPath();ctx.strokeStyle=varc('text');ctx.lineWidth=.85;ctx.moveTo(x(span),7);ctx.lineTo(x(span),h-21);ctx.stroke()
 for(let [col,a,b]of dots){ctx.fillStyle=col;ctx.beginPath();ctx.arc(a,b,3.5,0,TAU);ctx.fill()}
}
function homing(){
 const w=stage.clientWidth,h=stage.clientHeight,k=state.mode
 const ext={pair:[91,68],cut:[90,59],cell:[15,6.7],parts:[202,69],lock:[18,17.7],rear:[108,54],rig:[80,66]}[k]
 const dist=Math.max(ext[0]*h/w*1.1,ext[1]*1.15)/.554
 const off={pair:[1,.12,.25],cut:[1,0,.03],parts:[1,.17,.4],rear:[1,0,0],lock:[1,.12,.45],rig:[1,.09,.16],cell:[1,0,0]}[k]
 orbit.target.set(0,0,0)
 if(k=='cell')orbit.target.z=state.depth/2+.25-1.64
 if(k=='lock')orbit.target.set(19.40,-1.25,17.2)
 camera.position.copy(orbit.target).add(new THREE.Vector3(...off).normalize().multiplyScalar(dist))
 camera.zoom=1;camera.updateProjectionMatrix();camera.lookAt(orbit.target);orbit.update();request()
}
function value01(){
 switch(state.mode){
 case 'cell':return (state.depth-9.96)/(S.shoulder-9.96)
 case 'lock':return state.turn
 case 'rig':return state.progress
 case 'parts':return state.spread
 default:return posToT(state.depth)
 }
}
function renderPose(){
 const k=state.mode,a=k=='pair'||k=='cut'||k=='cell',bench=k=='rig',local=k=='cell',lock=k=='lock',rear=k=='rear'
 const snap=bench?sample(state.progress):null
 const x=state.depth,g=meta.backlash,sw=meta.illustrativeTransfer
 const D=a?(x<d0?x+g*(x+18)/(d0+18):x<sw?Math.min(x+g,sw):x):bench?snap.D:-18
 const theta=bench?snap.theta:lock?state.turn*deg*rad:a?(origin-(S.shoulder-Math.max(d0,x))*360/spec.thread.lead)*rad:0
 const h=gear(theta),bias=bench?snap.setback:0
 root.rotation.z=k=='cell'?Math.PI*.5:(k=='pair'||bench)?16*rad:0
 left.position.set(0,0,(a||bench)?.25-D*.5:rear?27:k=='parts'?31+state.spread*8:0)
 right.position.set(0,0,(a||bench)?.25+D*.5:rear?-27:-39)
 left.rotation.y=rear?(state.front?-1.:1.)*Math.PI/2:0;right.rotation.y=-left.rotation.y
 if(local){const z=D*.5+.25-1.64;camera.position.z+=z-orbit.target.z;orbit.target.z=z}
 for(const it of items){
    const {obj,p}=it,n=p.name
    obj.visible=!!p.localCell===local
    if(lock)obj.visible=n=='P26_blades'||n=='P26_housing'
    const spin=p.group=='ring'
    obj.rotation.z=spin?-theta:0
    let shift=spin?bias:0
    if(k=='parts'){
      if(gripNames.includes(n))shift=-56*state.spread
      if(n=='P26_keeper'||n=='P26_blades')shift=-38*state.spread
      if(n=='P26_shield'||n=='P26_shield_ring')shift=-20*state.spread
      if(n.endsWith('_grommet')||n.endsWith('_insulator_rim'))shift=(p.group=='socket'?-11:12)*state.spread
    }
    obj.position.set(0,0,shift)
    if(obj.visible)deform(it,D,theta,[h[1],h[2]])
    cutGroups(it,(k=='cut'||local)&&obj.visible)
 }
 const cover=D-bias-S.ring_front-S.band_red[1]
 el('status').hidden=!(k=='pair'||k=='cut'||bench)
 el('redText').textContent=cover>=0?'红带已遮住':'红带未全遮住'
 el('status').firstElementChild.style.background=cover>=0?'#228366':'#bb2538'
 el('motion').value=10000*value01()
 if(a){
    el('label').textContent=D<0?'端面间距':'插入深度';readout(Math.abs(D).toFixed(2),'mm')
    el('stageName').textContent=local?'单孔剖面 · 22D':k=='cut'?'轴向剖面':D<0?'分离状态':D>=S.shoulder-1e-5?'到达金属止挡':D<d0?'键槽导入':'螺纹对接'
    metrics([['导程','7.62 mm / 圈'],['名义转角',clamp((x-d0)/spec.thread.lead*360,0,360).toFixed(1)+'°'],['距台肩',travelText(S.shoulder-D)]])
 }
 if(local){
    let f=byName.get('cell_lip_pin').regular,pr=terminalState(D),j=clamp(Math.round((D-f.start)/(f.end-f.start)*(f.n-1)),0,f.n-1)
    let vals=state.out?f.return_force:f.force
    metrics([['胶件反力',vals[j].toFixed(3)+' N'],['针孔轴向分量',pr[state.out?2:1].toFixed(3)+' N'],['两片簧法向力之和',pr[0].toFixed(3)+' N']])
    el('stageDesc').textContent=D<10.198?'针尖接近导入口':D<11.771?'进入导向孔':D<12.17?'夹簧张开':D<f.start?'直杆滑动':'端面密封接触段'
    el('outBranch').classList.toggle('on',state.out);el('loadBranch').classList.toggle('on',!state.out)
 }
 if(lock){
    readout((state.turn*deg).toFixed(2),'°')
    el('stageName').textContent='双排止退 · 局部放大'
    metrics([['第一片径向反力',h[6].toFixed(2)+' N'],['第二片径向反力',h[7].toFixed(2)+' N'],['旋紧方向阻矩',((h[3]+h[4])*.001).toFixed(3)+' N·m']])
 }
 if(rear){
    el('stageName').textContent=state.front?'对接面':'尾部封线体'
    el('frontPanel').classList.toggle('on',state.front);el('backPanel').classList.toggle('on',!state.front)
    metrics([['触点排列','25-35'],['金属针孔对数','128'],['定位键','N 位 · 五键']])
 }
 if(k=='parts'){metrics([]);readout(Math.round(state.spread*100),'%')}
 if(bench){
    readout(snap.t.toFixed(3),'s')
    el('stageName').textContent=snap.t<.19?'推进':snap.t<3.34?'旋紧':snap.t<3.63?'驱动卸载':snap.t<3.77?'重新接入':D<7.35?'退出':'旋松'
    metrics([['本体深度',travelText(D)],['螺套后移量',bias.toFixed(3)+' mm'],['驱动力矩',(snap.drive*.001).toFixed(3)+' N·m'],['止挡反力',snap.normal_seat.toFixed(1)+' N'],['承载针孔',Math.round(snap.pin_pairs)+' 对']])
 }
 el('wind').textContent=state.active===1?'暂停':local?'压合':bench?'播放':'旋紧'
 el('unwind').textContent=state.active===-1?'暂停':local?'退出':bench?'回到起点':'旋松'
 for(let [i,k]of ['open','photo','seat'].entries())el(k).classList.toggle('on',!rear&&Math.abs(value01()-presets()[i])<.0002)
 plot();root.updateMatrixWorld(true);request()
}
function presets(){
 return [0.,state.mode=='cell'?(11.89-9.96)/(S.shoulder-9.96):state.mode=='rig'?3.5/cycle.duration:state.mode=='lock'?.5:posToT(12.8),1.]
}
function setMode(k){
 state.mode=k;state.active=0;choose(null)
 const lock=k=='lock',rig=k=='rig',rear=k=='rear',local=k=='cell',parts=k=='parts'
 if(local&&state.depth<9.96)state.depth=11.89
 el('app').className=local?'modeCell':lock?'modeLock':rig?'modeRig':''
 el('stage').classList.toggle('local',local)
 const [title,note,about,foot]=notes[k]
 el('stageName').textContent=title;el('stageDesc').textContent=lock?'两排错开 4° · 参考构型':'左侧插头 · 右侧插座'
 el('name').textContent=note;el('about').textContent=about;el('note').textContent=foot
 el('footerCaption').textContent=rig?'实算同轴台架 · 不含机械手':lock?'独立弹片计算 · 螺套内部':'几何演示 · 触点已装齐'
 for(const b of document.querySelectorAll('nav button'))b.setAttribute('aria-pressed',String(b.dataset.mode===k))
 el('curveBox').hidden=!(rig||lock);el('legend').hidden=!lock
 el('plotTitle').textContent=lock?'两片弹簧径向让位量 · mm':'驱动力矩 · N·m'
 el('gapBlock').hidden=true;el('faceSwitch').hidden=!rear;el('branch').hidden=!local;el('value').textContent=''
 el('motion').hidden=rear;el('leftLabel').parentNode.hidden=rear
 el('adjust').hidden=false;el('shadow').hidden=!rig&&k!='pair'
 el('playback').hidden=rear||parts;el('quick').hidden=parts
 const labels=rig?['记录时间','开始','脱开']:lock?['齿圈相位','同一齿谷','下一齿谷']:parts?['分解距离','近','远']:rear?['观察一端','','']:['插入深度',local?'留隙':'分开','止挡']
 ;['label','leftLabel','rightLabel'].forEach((q,j)=>el(q).textContent=labels[j])
 el('motion').setAttribute('aria-label',labels[0])
 const btn=rig?['起点','卸载','脱开']:rear?['插头','两端','插座']:local?['留隙','张簧','到位']:lock?['0°','4°','8°']:['分离','对接','到位']
 ;['open','photo','seat'].forEach((q,j)=>el(q).textContent=btn[j])
 list(lock?kit.slice(0,2):parts?kit:k=='cut'?['P26_pin','S20_hood','S20_leaf','S20_gasket','P26_shield']:[])
 document.querySelector('aside').scrollTop=0
 el('hover').textContent=innerWidth<600?'拖动旋转 · 双指缩放':'拖动旋转 · 滚轮缩放 · 点选零件'
 renderPose();homing()
}
function changeBy(x){
 x=clamp(x,0,1)
 let k=state.mode
 if(k=='rig')state.progress=x
 else if(k=='parts')state.spread=x
 else if(k=='lock')state.turn=x
 else if(k=='cell')state.depth=9.96+x*(S.shoulder-9.96)
 else state.depth=tToPos(x)
 renderPose()
}
function tick(t){
 if(!state.active)return
 if(!state.t0)state.t0=t
 const dt=Math.min(.14,(t-state.t0)/1000);state.t0=t
 let progress=value01()+state.active*dt/(state.mode=='lock'?4:7)
 if(progress<=0&&state.active<0||progress>=1&&state.active>0)state.active=0
 changeBy(progress)
 if(state.active)requestAnimationFrame(tick)
}
function play(dir){
 if(state.mode=='rig'&&dir<0){state.active=0;changeBy(0);return}
 if(state.active==dir){state.active=0;renderPose();return}
 if(state.mode=='cell')state.out=dir<0
 if(value01()>=.999999&&dir>0)changeBy(0)
 if(value01()<=.000001&&dir<0)changeBy(1)
 const mustStart=!state.active
 state.active=dir;state.t0=0
 if(mustStart)requestAnimationFrame(tick)
}
function quick(i){
 state.active=0
 if(state.mode=='rear'){
    if(i==1){homing();return}
    const v=i==0?27:-27
    orbit.target.set(0,0,v);camera.position.set(113*Math.max(1,1/camera.aspect),0,v);orbit.update();request();return
 }
 changeBy(presets()[i]);homing()
}

function zoom(f){const d=camera.position.clone().sub(orbit.target);camera.position.copy(orbit.target).add(d.normalize().multiplyScalar(clamp(camera.position.distanceTo(orbit.target)*f,9,590)));orbit.update();request()}
function bind(){
 for(const b of document.querySelectorAll('nav button'))b.onclick=()=>setMode(b.dataset.mode)
 el('motion').oninput=e=>{state.active=0;changeBy(+e.target.value/10000)}
 el('gap').oninput=e=>{state.spread=+e.target.value/100;renderPose()}
 el('frontPanel').onclick=()=>{state.front=true;renderPose();homing()}
 el('backPanel').onclick=()=>{state.front=false;renderPose();homing()}
 el('outBranch').onclick=()=>{state.out=true;state.active=0;renderPose()}
 el('loadBranch').onclick=()=>{state.out=false;state.active=0;renderPose()}
 for(let [i,k]of ['open','photo','seat'].entries())el(k).onclick=()=>quick(i)
 el('wind').onclick=()=>play(1);el('unwind').onclick=()=>play(-1)
 el('home').onclick=()=>{choose(null);homing()}
 el('zoomOut').onclick=()=>zoom(1.18);el('zoomIn').onclick=()=>zoom(.84)
 el('pick').onclick=()=>choose(null)
 const ray=new THREE.Raycaster(),point=new THREE.Vector2()
 let down=null
 canvas.addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY]})
 canvas.addEventListener('pointerup',e=>{
   if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>4)return
   let r=canvas.getBoundingClientRect()
   point.set(2*(e.clientX-r.left)/r.width-1,-2*(e.clientY-r.top)/r.height+1)
   ray.setFromCamera(point,camera)
   const hits=ray.intersectObjects(items.filter(m=>m.obj.visible).map(m=>m.obj),false)
   const h=hits.find(h=>!['cut','cell'].includes(state.mode)||h.point.x<0)
   if(!h){choose(null);return}
   if(state.mode=='rear'){quick(h.object.name.startsWith('P26')?0:2);return}
   let name=h.object.name
   if(gripNames.includes(name))name='P26_coupling_ring'
   choose(name)
 })
 window.addEventListener('keydown',e=>{
   if(['INPUT','BUTTON'].includes(e.target.tagName))return
   const k=e.key.toLowerCase()
   if(k=='escape')choose(null)
   if(k=='0')homing()
   if(k>='1'&&k<='7'&&k.length==1)setMode(['pair','cut','cell','lock','rear','parts','rig'][+k-1])
   if(k=='+'||k=='=')zoom(.80)
   if(k=='-')zoom(1.24)
 })
 new ResizeObserver(()=>resize()).observe(stage)
 new ResizeObserver(()=>plot()).observe(el('lines'))
 el('lines').addEventListener('click',e=>{state.active=0;changeBy((e.offsetX-33)/(el('lines').clientWidth-42))})
 DARK.addEventListener('change',()=>plot())
}
try{
 studio();read();resize(false);bind()
 const param=new URLSearchParams(window.location.search),start=param.get('view')
 setMode(order.includes(start)?start:'pair')
 el('loading').hidden=true
 requestAnimationFrame(()=>{document.documentElement.dataset.ready='1'})
}catch(e){
 el('loading').textContent='无法载入三维模型。请确认浏览器已启用 WebGL 2。'+e.message;console.error(e);throw e
}
