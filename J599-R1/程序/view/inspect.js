import * as THREE from "three";
import {OrbitControls} from "three/examples/jsm/controls/OrbitControls.js";
import {RoomEnvironment} from "three/examples/jsm/environments/RoomEnvironment.js";
import {toCreasedNormals} from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import {gunzipSync} from "three/examples/jsm/libs/fflate.module.js";
const doc=document, el=id=>doc.getElementById(id), stage=el('stage'), model=el('mesh'), plot=el('profile'),D=window.JDATA;
const style=k=>getComputedStyle(doc.documentElement).getPropertyValue('--'+k).trim(), lights=matchMedia('(prefers-color-scheme:dark)');
const s3=new THREE.Scene(),camera=new THREE.OrthographicCamera(-1,1,1,-1,.01,1300);
let controls,renderer,view='pair',mode='faces',cut=false,sceneGroup,ringNode,shadow,ready=false;
const slice=new THREE.Plane(new THREE.Vector3(0,-1,0),.00137);
const INDEX=new Map(), geoCache=new Map(), capCache=new Map(), materials=new Map();
let blob,scheduled,targets=[];
function schedule(){if(!scheduled)scheduled=requestAnimationFrame(()=>{scheduled=0;if(view==='seal')seal();else if(renderer)renderer.render(s3,camera)})}
function init(){
  renderer=new THREE.WebGLRenderer({canvas:model,alpha:true,antialias:true,powerPreference:'low-power',preserveDrawingBuffer:true});
  renderer.setPixelRatio(Math.min(1.65,window.devicePixelRatio||1));
  renderer.localClippingEnabled=true;
  renderer.toneMapping=THREE.ACESFilmicToneMapping; renderer.toneMappingExposure=.97;
  renderer.setClearColor(0,0);
  controls=new OrbitControls(camera,model);controls.enableDamping=false;controls.screenSpacePanning=true;controls.rotateSpeed=.77;
  controls.minZoom=.46;controls.maxZoom=12;controls.addEventListener('change',schedule);
  const pm=new THREE.PMREMGenerator(renderer), room=new RoomEnvironment();
  s3.environment=pm.fromScene(room,.032).texture;pm.dispose();room.dispose();s3.environmentIntensity=.93;
  const lt=new THREE.DirectionalLight(0xfff3df,2.05);lt.position.set(50,74,60);s3.add(lt);
  const rim=new THREE.DirectionalLight(0xc6e6ff,1.7);rim.position.set(-60,38,-40);s3.add(rim);
  s3.add(new THREE.HemisphereLight(0xeeffff,0x7d92a1,.73));
  let raw=atob(el('atlas').textContent.trim()),bytes=new Uint8Array(raw.length);
  for(let i=0;i<bytes.length;i++)bytes[i]=raw.charCodeAt(i);
  blob=gunzipSync(bytes);el('atlas').remove();for(let m of D.parts)INDEX.set(m.n,m);
  let start=[0,0];
  model.addEventListener('pointerdown',e=>{start=[e.clientX,e.clientY]});
  model.addEventListener('pointerup',e=>{
    if(Math.hypot(e.clientX-start[0],e.clientY-start[1])>5)return;
    const r=model.getBoundingClientRect(),u=(e.clientX-r.left)/r.width,v=(e.clientY-r.top)/r.height;
    const ray=new THREE.Raycaster();ray.setFromCamera(new THREE.Vector2(2*u-1,1-2*v),camera);
    const hit=ray.intersectObjects(targets,false).find(t=>!t.object.material.clippingPlanes||t.point.y<=.002);
    if(hit){let a=hit.object.userData;let i=hit.instanceId;
      el('focus').textContent=a.label+(typeof i==='number'&&a.ids.length>1?'　#'+(a.ids[i]+1):'');
    }
  });
  ready=true;
}
function getGeometry(o,cap=false){
 const pool=cap?capCache:geoCache;
 if(pool.has(o.n))return pool.get(o.n);
 let g=new THREE.BufferGeometry();
 if(cap){
   let x=new Float32Array(blob.buffer,blob.byteOffset+o.x[0],o.x[1]),p=new Float32Array(x.length*3/2);
   for(let j=0;j<x.length/2;j++)p.set([x[2*j],.00137,x[2*j+1]],3*j);
   g.setAttribute('position',new THREE.BufferAttribute(p,3));
 }else{
   const a=new Int16Array(blob.buffer,blob.byteOffset+o.v[0],o.v[1]),p=new Float32Array(a.length);
   for(let j=0;j<a.length;j++)p[j]=a[j]/o.k;
   const y=new Int32Array(blob.buffer,blob.byteOffset+o.f[0],o.f[1]),z=new Uint32Array(y.length);
   let q=0;for(let j=0;j<y.length;j++)z[j]=q+=y[j];
   g.setAttribute('position',new THREE.BufferAttribute(p,3));g.setIndex(new THREE.BufferAttribute(z,1));
 }
 if(o.n.startsWith('BB')||o.n.startsWith('DD'))g=toCreasedNormals(g,.36);else g.computeVertexNormals();
 if(o.ao && !cap){
   const vals=new Uint8Array(blob.buffer,blob.byteOffset+o.ao[0],o.ao[1]);g.setAttribute('access',new THREE.BufferAttribute(vals,1,true));
 }
 g.computeBoundingSphere();pool.set(o.n,g);return g
}
function mat(o,clipped,section=false){
 let key=[o.n,clipped,section].join('_');if(materials.has(key))return materials.get(key);
 let metal=o.m==='aluminum'||o.m==='steel',copper=o.m==='copper',m;
 let col=new THREE.Color(o.c);
 if(o.n.endsWith('S20_face'))col.set('#3d5555');
 if(o.n.endsWith('P26_seal_support'))col.set('#294e50');
 if(o.n.endsWith('P26_pin')||o.n.endsWith('S20_sleeve')||o.n.endsWith('S20_leaf'))col.set('#e9a039');
 if(o.n==='P26_coupling_ring')col.set('#8a939a');
 if(section){
   if(o.n==='P26_coupling_ring')col.set('#37768c');
   if(o.n.startsWith('P26_crown_'))col.set('#916038');
   if(o.n.includes('pawls'))col.set('#d99a43');
   col.lerp(new THREE.Color(0xffffff),metal?.14:.1);
   m=new THREE.MeshBasicMaterial({color:col,side:THREE.DoubleSide,toneMapped:false});
 }else{
   m=new THREE.MeshStandardMaterial({color:col,metalness:metal?.82:copper?.72:o.m==='alloy'?.32:.035,
     roughness:metal?.32:copper?.36:o.m==='alloy'?.41:.64,envMapIntensity:metal?1.05:copper?1.08:.54,
     side:THREE.FrontSide,clippingPlanes:clipped?[slice]:null});
 }
 if(o.ao&&!section){
    m.onBeforeCompile=s=>{
       s.vertexShader='attribute float access; varying float lightFraction;\n'+s.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nlightFraction=access;');
       s.fragmentShader='varying float lightFraction;\n'+s.fragmentShader.replace('#include <opaque_fragment>','outgoingLight *= (.26+.80*lightFraction);\n#include <opaque_fragment>');
    };
    m.customProgramCacheKey=()=>'j599_embree';
 }
 materials.set(key,m);return m
}
function place(name,node,single=false,solid=false){
 const a=INDEX.get(name);
 if(!a)throw Error(name);
 const pts=single?[[0,0,0]]:a.i,all=pts.map((p,i)=>i);
 const clipped=cut&&!solid;
 const put=(ids,section=false)=>{
   if(!ids.length)return;
   const material=mat(a,clipped&&!section,section);
   const obj=new THREE.InstancedMesh(getGeometry(a,section),material,ids.length);
   let m=new THREE.Matrix4();
   for(let j=0;j<ids.length;j++)obj.setMatrixAt(j,m.makeTranslation(...pts[ids[j]]));
   obj.instanceMatrix.needsUpdate=true;
   obj.userData={label:a.s,ids};obj.frustumCulled=false;obj.name=name;
   node.add(obj);targets.push(obj)
 };
 put(clipped?all.filter(i=>pts[i][1]<=0):all);
 if(clipped&&a.x[1])put(all.filter(i=>Math.abs(pts[i][1])<.01),true);
}
const choices={pair:[['faces','并排'],['front','正视'],['axial','同轴半剖']],thread:[['teeth','三路牙'],['ring','连接环'],['bearing','止推肩']],pin:[['entry','针孔剖面'],['detail','簧片'],['tip','密封背腔']],seal:[['lip','针侧胶垫'],['ringseal','周边密封']]};
function change(page,option){
 view=page;mode=option||choices[page][0][0];
 doc.querySelectorAll('[data-page]').forEach(n=>n.setAttribute('aria-pressed',n.dataset.page===view));
 el('modes').replaceChildren(...choices[view].map(([id,label])=>{
   const z=doc.createElement('button');z.textContent=label;z.setAttribute('aria-pressed',mode===id);z.dataset.mode=id;
   z.onclick=()=>change(view,id);return z;
 }));
 el('control').hidden=true;el('status').hidden=true;el('fallback').hidden=true;plot.hidden=view!=='seal';model.hidden=view==='seal';
 el('hint').textContent='拖动旋转　滚轮缩放　点选零件';
 el('focus').textContent='';
 if(sceneGroup){s3.remove(sceneGroup);targets.forEach(z=>z.dispose());targets=[]}
 sceneGroup=new THREE.Group();s3.add(sceneGroup);
 if(view==='seal'){sealView();schedule();return}
 cut=['axial','ring','bearing','entry','detail','tip'].includes(mode);
 let a=new THREE.Group(),b=new THREE.Group(),ringNode=new THREE.Group();
 sceneGroup.add(a);sceneGroup.add(b);b.add(ringNode);
 if(ready){
   if(view==='pair'){
     for(const p of D.parts){
       if(!['socket','plug','ring'].includes(p.g))continue;
       if(!cut&&['P26_collet','S20_collet','P26_followers','P26_pawls','S20_bond','P26_bond'].includes(p.n.replace('lite_','')))continue;
       place(p.n,p.g==='socket'?a:p.g==='ring'?ringNode:b);
     }
     if(mode==='axial'){b.position.z=12;orient([-.25,1,.17],[1.,.25,0.],[0,0,6],98,55)}
     else{a.position.x=-30;b.position.x=30;b.rotation.y=Math.PI;
       if(mode==='front')orient([0,0,1],[0,1,0],[0,0,0],116,57);
       else orient([-.48,.35,1],[0,1,0],[0,0,-12],125,75)}
   }else if(view==='thread'){
     if(mode==='teeth'){
       for(let i=1;i<=3;i++){place('BB'+i,a);place('DD'+i,b)}
       b.position.z=6.5;orient([-.98,.24,.63],[0,1,0],[0,0,6.5],68,51)
     }else if(mode==='ring'){
       place('P26_coupling_ring',ringNode);place('P26_mark',ringNode);
       orient([-.8,1.4,-.52],[.05,0,1],[0,0,11.5],55,38)
     }else{
       for(const p of D.parts)if(['P26_coupling_ring','P26_crown_1','P26_crown_2','lite_P26_pawls','P26_followers','P26_housing'].includes(p.n))place(p.n,p.g==='ring'?ringNode:b);
       orient([0,1,.035],[1.,0,0],[19.35,0,18.45],14.5,10.4);
     }
   }else{
     for(let k of ['S20_leaf','S20_hood','S20_sleeve'])place(k,a,true);
     if(mode==='entry'){place('Cell_funnel',a,true);place('Cell_seat',a,true)}
     if(mode!=='detail'){
       for(let k of ['P26_pin','P26_lip','Cell_mat'])place(k,b,true,k==='P26_pin');
       b.position.z=-10.68;
     }
     if(mode==='detail')orient([.03,1,-.081],[1,0,0],[0.,0.,-3.85],7.4,3.65);
     else if(mode==='tip')orient([.03,1,.01],[1,0,0],[0.,0.,3.5],5.0,3.3);
     else orient([.03,1,-.035],[1,0,0],[0.,0.,-.97],12.2,5.4)
   }
 }
 labels();
 if(mode==='bearing')slider('连接环后退量',0,100,50,n=>{
   if(ready)ringNode.position.z=n/100;
   else if(D.backup['bearing_'+n])el('fallback').src=D.backup['bearing_'+n];
   schedule();return (n/100).toFixed(2)+' mm'
 });
 if(!ready){model.hidden=true;el('hint').textContent='当前显示预渲染视图';el('fallback').src=D.backup[mode]||D.backup.faces||'';el('fallback').hidden=false}
 schedule();
}
let extent=[120,73];
function orient(dir,up,look,w,h){
 extent=[w,h];
 camera.position.copy(new THREE.Vector3(...dir).normalize().multiplyScalar(180)).add(new THREE.Vector3(...look));
 camera.up.set(...up).normalize();camera.zoom=1;controls.target.set(...look);
 camera.lookAt(controls.target);controls.update();layout();
}
function layout(){
 const w=stage.clientWidth,h=stage.clientHeight;if(w<10||h<10)return;
 if(view==='seal'){schedule();return}
 if(!ready)return;
 renderer.setSize(w,h,false);let a=w/h,b=Math.max(extent[0]/a,extent[1])*.5;
 camera.top=b;camera.bottom=-b;camera.left=-b*a;camera.right=b*a;camera.updateProjectionMatrix();schedule()
}
function info(label,title,desc,rows,note,legend){
 el('type').textContent=label;el('title').textContent=title;el('desc').textContent=desc;
 el('data').innerHTML=rows.map(([l,v,u])=>'<div class="value"><dt>'+l+'</dt><dd>'+v+'<small>'+(u||'')+'</small></dd></div>').join('');
 el('note').innerHTML='<strong>'+note[0]+'</strong>'+note[1];
 el('legend').innerHTML=legend.map(([c,s])=>'<span><i style="background:'+c+'"></i>'+s+'</span>').join('')
}
function slider(name,min,max,value,cb){
 el('control').hidden=false;const s=el('slide');s.min=min;s.max=max;s.step=(!ready&&mode==='bearing')?25:1;s.value=value;el('slideLabel').textContent=name;
 const draw=()=>{el('current').textContent=cb(Number(s.value))};s.oninput=draw;draw();
}
function labels(){
 const set=(a,b)=>{el('tag').textContent=a;el('focus').textContent=b};
 const regular=[['#a1acb5','铝合金壳体'],['#cf8c36','触件'],['#378f80','密封件']];
 if(view==='pair'){
   set(mode==='axial'?'分离展示　·　纵向半剖':'插合端面　·　同一比例','左侧 /20 插座　　右侧 /26 插头');
   info('01　/　总图','方盘插座与直式插头','J599/20FJ35SN 插座配 J599/26FJ35PN 插头。主键朝上，四个副键按 N 位分布。',[['壳体号','25','J'],['触点','128','× 22D'],['方盘边长','46.0','mm'],['连接环最大外径','47.346','mm']],[mode==='axial'?'剖面基准':'端面方向',mode==='axial'?'两件相隔 12 mm，便于检查内孔与键槽。此图未模拟装配动作。':'左右同时展示插合面。实物相对时，针号按镜像一一对应。'],regular);
 }else if(view==='thread'){
   if(mode==='bearing'){
    set('连接环　·　局部纵剖','环内挡边在两道台肩之间移动');
    info('02　/　轴向游隙','止推肩与防松齿圈','拖动滑块，观察连接环内挡边与两道台肩之间的自由行程。',[['内挡边厚度','0.85','mm'],['台肩净距','1.85','mm'],['总行程假设','1.00','mm']],[ '待实测','1.00 mm 沿用工程估计。它与两侧螺纹的齿侧间隙分开计算。防松齿圈为等效结构。'],[['#918077','防松齿圈'],['#468099','连接环']]);
   }else{
    set(mode==='teeth'?'牙面分件　·　同色为同一序号':'内螺纹　·　半剖','三头右旋　　相邻起点相差 120°');
    info('02　/　旋合副',mode==='teeth'?'三路螺旋牙':'内牙与前端导入段',mode==='teeth'?'仅显示内外牙工作表面，移去筒壁。三条螺旋沿同一轴线分布。':'前端是光滑导入段，内牙逐渐进入全牙高，靠近台肩处留出退刀空间。',[['螺距','2.54','mm'],['导程','7.62','mm/转'],['外螺纹中径','40.2336','mm'],['内螺纹中径','40.5638','mm'],['轴向齿侧间隙','0.1906','mm']],['尺寸依据','中径取同系列互配范围中值。首牙相位和退刀长度取工程参考，尚无厂家刀具图。'],mode==='teeth'?[['#168f94','第一头'],['#c7752e','第二头'],['#596fc7','第三头']]:regular);
   }
 }else{
   set('22D　·　局部纵剖',mode==='detail'?'护套和弹性簧片':mode==='tip'?'针侧密封凸台　·　背面锥腔':'插孔与护套在左，插针在右');
   info('03　/　单个接触件',mode==='tip'?'密封背腔':mode==='detail'?'插孔簧片':'插针与插孔',mode==='tip'?'锥形空腔给胶垫受压时的变形留出空间。形状按接口剖面重建。':'针尖采用圆弧过渡。孔口有短直段和 45° 导向斜面，内部簧片与金属护套分开。',[['插针直径','0.770','mm'],['孔口直径','1.650','mm'],['直孔直径','0.9271','mm'],['单边间隙','0.0786','mm'],['针尖侧向刚度','38.53','N/mm']],['适用范围','针径取自国产说明书。四瓣簧片、夹持位置及材料为未标定的参考结构。'],regular)
 }
}

let step=30,sealData;
function sealView(){
 const lip=mode==='lip';sealData=D[mode==='lip'?'lip':'ring'];
 el('tag').textContent='轴对称截面　·　有限元位移场';
 el('focus').textContent=lip?'单个针位　·　含背腔':'整圈静密封　·　座内截面';
 el('hint').textContent='虚线为自由轮廓';
 slider('局部压缩检具位置',0,sealData.station.length-1,step,n=>{
    step=n;const pos=sealData.station[n];
    info('04　/　独立压缩检具',lip?'针侧密封凸台':'周边静密封',lip?'锥腔在压缩中收拢。图中每一帧来自该针位的有限元计算。':'插头前沿先碰到胶圈，继续压缩后外壳台肩才抵紧。',[['检具位置',pos.toFixed(4),'mm'],['金属台肩位置','15.0114','mm'],['单位剪切模量反力',sealData.load[n].toFixed(lip?3:2),'N/MPa']],['如何读数','反力按参考剪切模量归一化。实际胶料硬度和压缩曲线未知，不能直接用作整件装配力。'],[['#219486','弹性体'],['#72889c','刚性检具'],...(lip?[['#cf8c36','插针']]:[])]);
    schedule();return pos.toFixed(4)+' mm';
 })
}
function seal(){
 if(view!=='seal'||!sealData)return;
 const ctx=plot.getContext('2d'),w=stage.clientWidth,h=stage.clientHeight,ratio=window.devicePixelRatio||1;
 plot.width=Math.round(w*ratio);plot.height=Math.round(h*ratio);ctx.scale(ratio,ratio);
 const lip=mode==='lip',q=sealData,D0=q.station[step],shape=q.outline[step],un=q.outline[0];
 const left=lip?-.04:16.71,right=lip?1.61:19.43,top=lip?12.78:14.00,bottom=lip?15.32:16.65;
 const u=Math.min((h-24)/(bottom-top),(w-22)/(right-left));
 const X=x=>w/2+(x-(left+right)*.5)*u,Y=y=>h/2+(y-(top+bottom)*.5)*u;
 function outline(rows,fill,line,dash=[]){
   ctx.beginPath();rows.forEach(([x,y],i)=>{if(i===0)ctx.moveTo(X(x),Y(y));else ctx.lineTo(X(x),Y(y))});ctx.closePath();
   if(fill){ctx.fillStyle=fill;ctx.fill()}
   if(line){ctx.setLineDash(dash);ctx.strokeStyle=line;ctx.lineWidth=1.15;ctx.stroke();ctx.setLineDash([])}
 }
 ctx.save();ctx.beginPath();ctx.rect(X(left),Y(top),u*(right-left),u*(bottom-top));ctx.clip();
 if(lip)outline([[.055,top],[.385,top],[.385,15.21],[.055,15.21]],'#d8a247',style('brass'));
 let tool=q.cut.map(p=>[p[0],p[1]+D0]);
 if(lip)tool.push([1.6,top-5]);
 outline(tool,style('body'),style('band'));
 const bot=lip?15.0114:16.255;
 outline([[lip?.385:17.20,bot],[lip?1.2725:19.1,bot],[lip?1.2725:19.1,bot+.14],[lip?.385:17.20,bot+.14]],style('grey'),style('quiet'));
 outline(shape,'#219486',style('teal'));
 outline(un,null,style('ink'),[4,4]);
 const lo=lip?.385:17.22436,hi=lip?1.2725:19.10;
 ctx.restore();
 const y0=Y(bot)+u*.23;
 ctx.font='12px "Noto Sans CJK SC",sans-serif';ctx.textAlign='center';ctx.fillStyle=style('quiet');
 ctx.fillText('固定支承',(X(lo)+X(hi))*.5,Math.min(h-6,y0));
 const mm=lip?.25:.5;
 ctx.beginPath();ctx.moveTo(14,h-19);ctx.lineTo(14+mm*u,h-19);ctx.lineWidth=2;ctx.strokeStyle=style('ink');ctx.stroke();ctx.textAlign='left';
 ctx.fillText(mm+' mm',14,h-26);
}
doc.querySelectorAll('[data-page]').forEach(n=>n.onclick=()=>change(n.dataset.page));
try{init()}catch(e){console.info('3D unavailable, using cached views',e);ready=false;}
change('pair','faces');
new ResizeObserver(layout).observe(stage);lights.addEventListener('change',schedule);
