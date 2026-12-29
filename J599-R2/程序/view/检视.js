import {prepareTraces, chart, sample} from './曲线.js'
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
 if(m.kind=='aluminum'){color='#d5d1c6';rough=.236;metalness=.944}
 if(m.kind=='steel'){rough=.27;metalness=.88}
 if(m.kind=='copper'){rough=.375;metalness=.72}
 if(m.name.endsWith('_grommet')){color='#16aa5c';rough=.78}
 if(m.name.endsWith('_mark')||m.name=='S20_blue'){rough=.38;color='#0092f2';metalness=.23}
 if(m.name=='P26_fixed'){color='#28302e';rough=.48}
 if(m.name=='P26_moving'){color='#b5976d';rough=.49}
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
 prepareTraces(meta,buf)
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
    const f=p.name=='P26_moving'||p.name=='P26_wave'||p.name=='P26_fixed'?.43:.28
    for(let i=0;i<a.length;i++)c[i*3]=c[i*3+1]=c[i*3+2]=Math.round(255*cavityShade(p.name,v,i,f+(1-f)*a[i]/255))
    geometry.setAttribute('color',new THREE.BufferAttribute(c,3,true))
  }
  const mat=shade(p,Boolean(p.ao)),n=p.xyz.length
  const obj=n>1?new THREE.InstancedMesh(geometry,mat,n):new THREE.Mesh(geometry,mat)
  if(n>1)for(let i=0;i<n;i++)obj.setMatrixAt(i,new THREE.Matrix4().makeTranslation(...p.xyz[i]))
  obj.name=p.name
  let base=(p.field||p.name=='P26_wave'||p.name=='P26_shield'||p.name.endsWith('_leaf'))?v.slice():null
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
  if(p.name=='P26_moving')col='#d38a44'; if(p.name=='P26_fixed')col='#37504e'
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
 }else if(p.name=='P26_wave'){
   for(let j=0;j<v.length;j+=3)v[j+2]-=dy*.5*(1+Math.cos(L.wave_count*Math.atan2(v[j+1],v[j])))
 }else if(p.name=='P26_shield'&&depth>8.1){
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
const lockNames=['P26_wave','P26_moving','P26_fixed'],gripNames=['P26_coupling_ring','P26_mark','P26_type']
const poseNote={
 pair:['对接姿态','左侧插头 · 右侧方形法兰插座','插头与方盘插座','插头本体受五个键约束，螺套沿三头螺纹前进。拧到金属止挡时，螺套完全遮住红带。','蓝带标明压接后松式结构。红带提示对接位置，单凭红带不能计算力矩。'],
 cut:['轴向剖面','切面通过主键与连接器轴线','从接口看内部','沿轴切开壳体，观察螺套内牙、屏蔽簧片、界面密封和尾端保持件。点选零件可查看名称。','螺纹位置按名义接触分支显示。胶件沿有限元加载曲线变形，簧片作局部让位示意。'],
 lock:['防松组件','左侧静棘轮 · 中间动棘轮 · 右侧波形垫圈','端齿怎样防松','动棘轮随螺套转动，静棘轮由壳体止转，波形垫圈压紧两片端齿。沿缓坡爬升较慢，反向越过陡坡时需要更大的瞬时力矩。','图示 68 齿取自同系列光纤型的公开图例。样件的齿数、齿形和弹簧预压待实测。'],
 rig:['整圈台架','1 g · 同轴 · 实际计算记录','旋紧、释放与旋松','有限刚度的驱动器给螺套施加轴力和扭矩。旋紧后驱动完全卸载，再反转并拉出。没有给本体指定进给速度。','显示每毫秒的平均驱动力矩。模型不含机械手或线束，载荷取决于试算输入和材料假设。'],
 cell:['64 号孔 · 局部剖面','绿色为插头密封凸台，深灰为插座导入口','看清金属插孔','灰色导入口后方可装一组金属插孔。选择 C 可见针尖进入护筒、推开夹簧、压缩密封凸台。','金色标识接触件。'],
 rear:['从线缆端观察','左侧插头 · 右侧插座','两端各 128 个孔','两面都从尾端看，编号呈镜像。白圈标出 1 号孔，折线分隔编号列。点击左右孔阵可分别放大。','绿色部分是封线体。仅凭背面孔口，无法判断内部有没有安装金属插孔。'],
 parts:['沿轴分开','间距只用于展示结构','检查装配层次','将尾部卡环、两片端齿、波形垫圈和螺套分开展示。插头与插座保留内部的绝缘和密封件。','分解视图为观察用排布，实际拆解可能会损坏卡扣。未指定样件的拆装工艺。']
}
const state={progress:.50,front:false,mode:'pair',depth:13.62,metal:0,out:false,turn:.32,spread:.72,part:null,active:0,t0:0}
const labelKit=()=>['A 空孔','B 装孔','C 满针'][state.metal]
const cellMin=()=>state.metal===2?9.96:13.45
const cellMiddle=()=>state.metal===2?11.89:14.28
function terminalState(dep){
 const g=meta.rig.pins,k=clamp((dep-g.start)/g.step,0,g.n-1),a=Math.min(Math.floor(k),g.n-2)
 return Array.from({length:g.width},(_,i)=>g.arr[a*g.width+i]*(1-k+a)+g.arr[(a+1)*g.width+i]*(k-a))
}
function selectBuild(index){
 state.metal=index
 if(state.mode=='cell'&&state.depth<cellMin())state.depth=cellMiddle()
 setMode(state.mode)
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
const partsColors={'P26_pin':metalTint('pin'),'S20_hood':metalTint('S20_hood'),'S20_leaf':metalTint('S20_leaf'),'P26_moving':'#cb894b','P26_fixed':'#405952','P26_wave':'#98a5ab','P26_shield':'#c5984c','S20_gasket':'#426453','P26_lip':'#319266','P26_coupling_ring':'#bbb5a5','S20_housing':'#999487'}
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
function homing(){
 let w=stage.clientWidth,h=stage.clientHeight
 const mode=state.mode
 let cut=mode=='cut'||mode=='cell',rear=mode=='rear',parts=mode=='parts',lock=mode=='lock'
 const base=parts?[172,68]:rear?[107,50]:lock?[84,48]:cut?[67,52]:[69,69]
 let dist=Math.max(base[0]*h/w*1.11,base[1]*1.22)/(.554)
 if(mode=='pair'&&state.depth<0)dist=Math.max(dist,102*h/w*1.1/.554)
 const off=parts?new THREE.Vector3(1,.22,.36):rear?new THREE.Vector3(1,0,0):lock?new THREE.Vector3(1,.21,-.48):cut?new THREE.Vector3(1,0,.065):new THREE.Vector3(1,.045,.102)
 orbit.target.set(0,0,0);camera.position.copy(off.normalize().multiplyScalar(dist))
 if(mode=='cell'){
   const z=state.depth/2+.25-(state.metal==2?1.64:1.44)
   orbit.target.set(0,0,z);camera.position.set(state.metal==2?Math.max(11.,14.7/camera.aspect):Math.max(9.3,11.4/camera.aspect),0,z)
 }
 camera.up.set(0,1,0);camera.zoom=1;camera.updateProjectionMatrix();camera.lookAt(orbit.target);orbit.update()
 request()
}
function readout(value,unit){el('value').innerHTML='<b>'+value+'</b> '+unit}
function metrics(values){
 const d=el('metrics');d.hidden=!values.length
 d.innerHTML=values.map(([k,v])=>'<div class="subrow" style="min-height:26px"><span>'+k+'</span><span>'+v+'</span></div>').join('')
}
function renderPose(){
 const {mode,metal,spread}=state,assembler=mode=='pair'||mode=='cut'||mode=='cell',lock=mode=='lock',rear=mode=='rear',parts=mode=='parts'
 let x=state.depth,bs=meta.backlash,sw=meta.illustrativeTransfer
 let D=assembler?(x<d0?x+bs*(x+18)/(d0+18):x<sw?Math.min(x+bs,sw):x):-18.
 let psi=(lock?state.turn*degTooth:assembler?origin-(S.shoulder-Math.max(d0,x))*360/spec.thread.lead:0)*rad
 const bench=mode=='rig',snap=bench?sample(metal,state.progress):null
 if(bench){D=snap.D;psi=snap.theta}
 const frac=((psi*L.count/TAU)%1+1)%1
 const q=bench?snap.compression:L.height*Math.min(frac/L.broad_fraction,(1-frac)/(1-L.broad_fraction))
 root.rotation.z=mode=='cell'?Math.PI*.5:mode=='pair'||bench?S.grip.registered_roll_deg*rad:0
 const w=assembler||bench?D/2+.25:0
 left.position.set(0,0,assembler||bench?w-D:rear?26:lock?-21:0)
 right.position.set(0,0,assembler||bench?w:rear?-26:-43)
 left.rotation.y=rear?(state.front?-1:1)*Math.PI/2:0;right.rotation.y=-left.rotation.y
 if(mode=='cell'){
   const z=D/2+.25-(state.metal==2?1.64:1.44)
   camera.position.z+=z-orbit.target.z;orbit.target.z=z
 }
 if(rear){
    el('name').textContent=state.front&&metal===2?'128 对接触件':'两端各 128 个孔'
    el('stageName').textContent=state.front?'从对接面观察':'从线缆端观察'
    el('about').textContent=state.front?(metal==2?'左边为装齐的 128 根插针，右边是带有金属插孔的插座。':'左边为无针插头的密封凸台，右边为插座的深灰色导入口。白圈标出 1 号孔。'):poseNote.rear[3]
    el('note').textContent=state.front?'深灰色是插座对接面。孔口的白色反光和印字不能证明内部存在金属插孔。':poseNote.rear[4]
    el('frontPanel').classList.toggle('on',state.front);el('backPanel').classList.toggle('on',!state.front)
 }
 if(parts){left.position.z=28;right.position.z=-31}
 for(let it of items){
  const {obj,p}=it,n=p.name,ink=p.art
  const isPlug=p.group!='socket'
  obj.visible=(p.mask?p.mask.includes('ABC'[metal]):(!p.aux||Boolean(metal)))&&(!lock||lockNames.includes(n))
  if(rear&&!state.front&&!(n.endsWith('_grommet')||n.endsWith('_insulator_rim')||n.endsWith('_ink')||n.endsWith('_insert')||n.endsWith('_housing')||n=='P26_fixed'||gripNames.includes(n)||p.aux))obj.visible=false
  if(Boolean(p.localCell)!=(mode=='cell'))obj.visible=false
  if((mode=='pair'||bench)&&n.endsWith('_collet'))obj.visible=false
  const spin=['ring','wave','drive'].includes(p.group)
  obj.rotation.z=spin?-psi:0
  let offset=n=='P26_moving'?-q:0
  if(bench&&spin)offset+=snap.setback
  if(lock)offset+=spread*(n=='P26_wave'?-28:n=='P26_fixed'?28:0)
  if(parts){
    if(n=='P26_fixed')offset=28*spread
    if(n=='P26_moving')offset=17*spread
    if(n=='P26_wave')offset=8*spread
    if(gripNames.includes(n))offset=-36*spread
    if(n.endsWith('_grommet')||n.endsWith('_ink')||n.endsWith('_insulator_rim'))offset=isPlug?31*spread:-13*spread
    if(n=='P26_shield'||n=='P26_shield_ring')offset=-13*spread
  }
  obj.position.set(0,0,offset)
  if(obj.visible)deform(it,D,psi,q)
  cutGroups(it,(mode=='cut'||mode=='cell')&&obj.visible)
 }
 let t=posToT(state.depth)
 el('motion').value=10000*(bench?state.progress:mode=='cell'?(x-cellMin())/(S.shoulder-cellMin()):assembler?t:lock?state.turn:spread)
 el('gapOut').textContent=Math.round(spread*100)+'%'
 const cover=D-(bench?snap.setback:0)-S.ring_front-S.band_red[1]
 el('status').hidden=(!assembler&&!bench)||mode=='cell';el('status').firstElementChild.style.background=cover<0?'#bb2538':'#228366'
 el('redText').textContent=cover>=0?'红带已遮住':cover<=S.band_red[0]-S.band_red[1]?'红带露出':'红带部分可见'
 if(assembler){
   let abs=Math.abs(D).toFixed(2)
   el('label').textContent=D<0?'端面间距':'插入深度'
   el('stageName').textContent=mode=='cell'?'64 号孔 · '+labelKit():mode=='cut'?'轴向剖面':D<0?'插头与插座':D>=S.shoulder-1e-5?'到达金属止挡':x>=d0?'螺纹对接':'键槽导入'
   readout(abs,'mm')
   metrics([['导程',spec.thread.lead.toFixed(2)+' mm / 圈'],['螺纹段转角',clamp((x-d0)/spec.thread.lead*360,0,360).toFixed(1)+'°'],['距金属止挡',travelText(S.shoulder-D)]])
   for(let [key,d]of [['photo',mode=='cell'?cellMiddle():13.62],['seat',S.shoulder],['open',mode=='cell'?cellMin():-18]])el(key).classList.toggle('on',Math.abs(D-d)<.002)
 }
 if(mode=='cell'){
   const part=byName.get(metal===2?'cell_lip_pin':'cell_lip'),f=metal===1?part.optional:part.regular
   const j=clamp(Math.round((D-f.start)/(f.end-f.start)*(f.n-1)),0,f.n-1)
   const pr=terminalState(D),fr=(state.out?f.return_force:f.force)[j],R=(state.out?f.return_radius:f.radius)[j]
   let rows=[['胶孔最小半径',R.toFixed(3)+' mm'],['胶件轴向反力',fr.toFixed(3)+' N']]
   if(metal===2)rows.push(['针孔轴向分量',pr[state.out?2:1].toFixed(3)+' N'],['两片簧法向力之和',pr[0].toFixed(3)+' N'])
   else rows.push(['金属接触对数','0'])
   metrics(rows)
   el('note').textContent='显示单个孔位。胶件按剪切模量 1 MPa 计算。正号指向插头退出方向。两条路径分别从分离和压到底的状态开始。'
   el('stageName').textContent='单孔剖面 · '+labelKit()
   el('about').textContent=metal===2?'金色为插针，红铜色为夹簧，灰蓝色为护筒。拖动滑块或点「张簧」可看针尖进入。':metal===1?'灰蓝色护筒位于导入口后方。插头无针，胶唇可触及护筒。':'插头无针，灰色导入口后没有金属插孔。观察胶唇进入窄孔后如何变形。'
   el('name').textContent=['空孔内的密封凸台','装入金属插孔','插针如何撑开夹簧'][metal]
   el('stageDesc').textContent=metal===2?(D<10.198?'针尖接近导入口':D<11.771?'进入导向孔':D<12.17?'夹簧张开':D<f.start?'直杆滑动':'端面密封接触段'):'绿色密封凸台 · 深灰导入口'
   el('loadBranch').classList.toggle('on',!state.out);el('outBranch').classList.toggle('on',state.out)
 }
 if(bench){
   const t=snap.t
   el('stageName').textContent=t<.19?'推到牙面':t<3.34?'旋紧':t<3.63?'驱动卸载':t<3.77?'重新接入':D<7.35?'退出':'旋松'
   readout(t.toFixed(3),'s')
   el('stageDesc').textContent='1 g 同轴检具 · '+labelKit()
   metrics([['本体深度',travelText(D)],['螺套轴向偏移',snap.setback.toFixed(3)+' mm'],['驱动力矩',(snap.drive*.001).toFixed(3)+' N·m'],['止挡反力',snap.normal_seat.toFixed(1)+' N'],...(metal===2?[[Math.round(snap.pin_pairs)+' 对针孔轴向力',snap.pin_axial.toFixed(1)+' N']]:[])])
   for(let [key,v] of [['open',0],['photo',3.50],['seat',meta.rig.cycles[+metal].duration]])el(key).classList.toggle('on',Math.abs(t-v)<.006)
 }
 if(lock){
   readout((state.turn*degTooth).toFixed(2),'°')
   el('dot').setAttribute('cx',12+246*state.turn)
   el('dot').setAttribute('cy',55-45*q/L.height)
   metrics([['动轮让位量',q.toFixed(3)+' mm'],['参考齿距',degTooth.toFixed(3)+'°'],['参考齿高',L.height.toFixed(2)+' mm']])
 }
 if(parts){readout(Math.round(spread*100),'%');metrics([])}
 if(rear)metrics([['孔位排列','25-35'],['每端孔数','128'],['插头已装针数',metal===2?'128':'0'],['插座金属插孔',metal?'128':'0']])
 el('fit').textContent=['插头与插座均未安装金属接触件。','仅插座装入 128 组金属插孔，插头无针。','插头与插座装齐 128 对 22D 接触件。'][metal]
 el('badge').textContent='R2.3　·　'+labelKit()
 for(const [i,b]of [...el('kit').children].entries()){b.classList.toggle('on',i==metal);b.setAttribute('aria-pressed',String(i==metal))}

 el('wind').textContent=state.active==1?'暂停':mode=='cell'?'压合':'旋紧'
 el('unwind').textContent=state.active==-1?'暂停':mode=='cell'?'退出':'旋松'
 if(bench){
   el('wind').textContent=state.active?'暂停':'播放'
   el('unwind').textContent='回起点'
 }
 if(lock||bench)chart(mode,metal,state.progress)
 root.updateMatrixWorld(true)
 request()
}
function setMode(mode){
 state.mode=mode;state.active=0
 el('app').className=mode=='cell'?'modeCell':mode=='rig'?'modeRig':mode=='lock'?'modeLock':''
 el('curveBox').hidden=mode!='lock'&&mode!='rig'
 el('legend').hidden=mode!='lock'
 el('plotTitle').textContent=mode=='lock'?'同速正反转阻力矩 · N·m':'检具驱动力矩 · N·m'
 el('footerCaption').textContent=mode=='rig'?'四自由度计算回放 · 不含指力测量':'几何演示 · 名义牙面位置'
 document.querySelector('aside').scrollTop=0
 if(mode=='cell'&&state.depth<cellMin())state.depth=cellMiddle()
 el('branch').hidden=mode!='cell'
 el('stage').classList.toggle('local',mode=='cell')
 choose(null)
 const lock=mode=='lock',rear=mode=='rear',parts=mode=='parts'
 const [name,desc,heading,about,note]=poseNote[mode]
 el('name').textContent=heading;el('about').textContent=about;el('note').textContent=note
 el('stageName').textContent=name;el('stageDesc').textContent=desc
 el('shadow').hidden=mode!='pair'&&mode!='rig'
 for(let b of document.querySelectorAll('nav button'))b.setAttribute('aria-pressed',String(b.dataset.mode==mode))
 el('adjust').hidden=rear
 el('gapBlock').hidden=!lock;el('gap').value=Math.round(state.spread*100);el('law').toggleAttribute('hidden',!lock);el('faceSwitch').hidden=!rear
 el('quick').hidden=lock||parts||rear;el('playback').hidden=rear||parts;el('panelExtra').hidden=false
 const labels=mode=='rig'?['记录时间','开始','脱开']:lock?['端齿相位','齿谷','下一齿谷']:parts?['分解距离','收起','展开']:mode=='cell'?['插入深度','未接触','止挡']:['插入深度','分开','止挡']
 for(let [i,k]of ['label','leftLabel','rightLabel'].entries())el(k).textContent=labels[i]
 el('motion').setAttribute('aria-label',labels[0])
 if(rear){
    el('adjust').hidden=false;el('label').textContent='观察一端';el('value').textContent=''
    el('quick').hidden=false
 }
 el('motion').hidden=rear
 el('leftLabel').parentNode.hidden=rear
 for(let [i,k]of ['open','photo','seat'].entries()){
   let b=el(k);b.textContent=(mode=='rig'?['起点','卸载','脱开']:rear?['插头','两端','插座']:mode=='cell'?['留隙',state.metal===2?'张簧':'入口','到位']:['分开','照片位置','到位'])[i];b.classList.remove('on')
 }
 list(lock?lockNames.slice().reverse():mode=='cut'?['P26_shield','S20_gasket',state.metal===2?'P26_lip_full':'P26_lip',...(state.metal===2?['P26_pin','S20_leaf','S20_hood']:[])]:parts?['S20_housing','P26_coupling_ring','P26_shield','P26_wave','P26_moving','P26_fixed']:[])
 el('hover').textContent=window.innerWidth<600?'拖动旋转 · 双指缩放':'拖动旋转 · 滚轮缩放 · 点选零件'
 renderPose();homing()
}
function changeBy(x){
 const m=state.mode
 if(m=='rig')state.progress=clamp(x,0,1)
 else if(m=='lock')state.turn=clamp(x,0,1)
 else if(m=='parts'){state.spread=x;el('gap').value=Math.round(x*100)}
 else if(m=='cell')state.depth=cellMin()+clamp(x,0,1)*(S.shoulder-cellMin())
 else state.depth=tToPos(clamp(x,0,1))
 renderPose()
}
function animate(t){
 if(!state.active)return
 if(state.t0==0)state.t0=t
 const dt=Math.min(.135,(t-state.t0)/1000);state.t0=t
 let x=(state.mode=='rig'?state.progress:state.mode=='lock'?state.turn:state.mode=='cell'?(state.depth-cellMin())/(S.shoulder-cellMin()):posToT(state.depth))+state.active*dt/(state.mode=='lock'?3.2:7.0)
 if(x<=0&&state.active<0||x>=1&&state.active>0)state.active=0
 changeBy(x)
 if(state.active)requestAnimationFrame(animate)
}
function play(dir){
 if(state.mode=='cell'&&state.active===0)state.out=dir<0
 if(state.mode=='rig'&&dir<0){state.active=0;changeBy(0);return}
 const active=state.active
 if(active===dir){state.active=0;renderPose();return}
 const t=state.mode=='rig'?state.progress:state.mode=='lock'?state.turn:state.mode=='cell'?(state.depth-cellMin())/(S.shoulder-cellMin()):posToT(state.depth)
 if(dir>0&&t>.99999||dir<0&&t<.00001)changeBy(dir>0?0:1)
 state.active=dir;state.t0=0
 if(!active)requestAnimationFrame(animate)
}
function quick(i){
 state.active=0
 if(state.mode=='rig'){changeBy([0,3.5/meta.rig.cycles[+state.metal].duration,1][i]);homing();return}
 if(state.mode=='rear'){
   if(i==1){homing();return}
   const z=i==0?26:-26
   orbit.target.set(0,0,z);camera.position.set(108*Math.max(1,1/camera.aspect),0,z);orbit.update();request();return
 }
 state.depth=(state.mode=='cell'?[cellMin(),cellMiddle(),S.shoulder]:[-18,13.62,S.shoulder])[i];renderPose();homing()
}
function zoom(f){const d=camera.position.clone().sub(orbit.target);camera.position.copy(orbit.target).add(d.normalize().multiplyScalar(clamp(camera.position.distanceTo(orbit.target)*f,9,590)));orbit.update();request()}
function bind(){
 for(const b of document.querySelectorAll('nav button'))b.onclick=()=>setMode(b.dataset.mode)
 el('motion').oninput=e=>{state.active=0;changeBy(+e.target.value/10000)}
 el('gap').oninput=e=>{state.spread=+e.target.value/100;renderPose()}
 el('frontPanel').onclick=()=>{state.front=true;renderPose();homing()}
 el('backPanel').onclick=()=>{state.front=false;renderPose();homing()}
 for(let b of el('kit').children)b.onclick=()=>selectBuild('ABC'.indexOf(b.dataset.build))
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
   if(['a','b','c'].includes(k))selectBuild('abc'.indexOf(k))
   if(k>='1'&&k<='7'&&k.length==1)setMode(['pair','cut','cell','lock','rear','parts','rig'][+k-1])
   if(k=='+'||k=='=')zoom(.80)
   if(k=='-')zoom(1.24)
 })
 new ResizeObserver(()=>resize()).observe(stage)
 new ResizeObserver(()=>chart(state.mode,state.metal,state.progress)).observe(el('lines'))
 el('lines').addEventListener('click',e=>{if(state.mode=='rig'){state.active=0;changeBy((e.offsetX-32)/(el('lines').clientWidth-39))}})
 DARK.addEventListener('change',()=>chart(state.mode,state.metal,state.progress))
}
try{
 studio();read();resize(false);bind()
 const param=new URLSearchParams(window.location.search),start=param.get('view')
 state.metal=Math.max(0,['A','B','C'].indexOf(param.get('build')))
 setMode(Object.keys(poseNote).includes(start)?start:'pair')
 el('loading').hidden=true
 requestAnimationFrame(()=>{document.documentElement.dataset.ready='1'})
}catch(e){
 el('loading').textContent='无法载入三维模型。请确认浏览器已启用 WebGL 2。'+e.message;console.error(e);throw e
}
