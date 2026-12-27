import * as THREE from 'three'
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js'
const $=id=>document.getElementById(id), D=JSON.parse($('meta').textContent)
const TAU=Math.PI*2,rad=Math.PI/180,clamp=(x,l,h)=>Math.min(h,Math.max(l,x))
const fmt=(v,n=2)=>!isFinite(v)?'—':(Math.abs(v)<.5*10**-n?0:v).toFixed(n).replace('-','−')
const turns=D.phases.filter(x=>x[1]==6)
const marks=[
 [0,0,'取件','whole','腕部相机只拟合插座中心与轴线。全局相机定位托盘中的插头。'],
 [D.hand,D.hand,'夹持与试提','hand','三指合拢，短距离试提。用全局图像和手指编码器检查工件是否随手移动。'],
 [D.move,(D.move+D.t0)/2,'带线搬运','whole','保持三指夹持，沿规划路径送到插座上方。没有展示端面或读取键角的动作。'],
 [D.t0,Math.min(D.scan,D.clicks),'导入定心','face','轻触后卸载，沿两条互相垂直的方向探测侧向接触，回到估计中心。'],
 [D.scan,D.scan,D.has_scan?'轻压寻键':'试插','key',D.has_scan?'以 '+fmt(D.axial)+' N 为目标轻压并转动。观察轴力是否下降，轴向能否跟进。':'在当前姿态试插，记录轴向让位。'],
 [D.bins,D.bins,'柔顺推进','cut','小行程试插通过后继续跟进。越过 6 mm 时保留全部运动状态，接着向名义交接位推进。'],
 [Math.min(D.thread,D.calm),Math.min(D.thread,D.calm),'接触与换抓','face','控制器在本体约 '+fmt(D.transfer)+' mm 处切换。检查牙面何时接上载荷，张指以后本体如何移动。'],
 [turns[0][2],turns[0][2],'分段旋紧','hand','腕力调节轴向进给。三指靠摩擦拧动螺母，每段间卸载、退开、回腕和重抓。'],
 [D.relief,D.relief,'卸力与撤手','hand','尝试卸去轴向反力、松指并撤手，最后观察 3 秒。']
]
function axis(t){let i=0;while(i+1<marks.length&&t>=marks[i+1][0]-.00001)i++;return i}
const C=['#00776f','#b34e12','#436eb4','#74878a'], grid='#dbe4e3'
class Samples{
 constructor(buffer,[off,n,m]){this.a=new Float32Array(buffer,off,n*m);this.n=n;this.s=m}
 v(i,j=0){return this.a[i*this.s+j]}
 at(t){let l=0,h=this.n;while(l<h){let i=(l+h)>>1;if(this.v(i)<=t+.000011)l=i+1;else h=i}return Math.max(0,h-1)}
 row(t){let i=this.at(t);return this.a.subarray(i*this.s,(i+1)*this.s)}
}
let data,Q,pre,E,B,K,renderer,scene,camera,orbit,models=[],clip,desk,root,look,project,failed3d=false
let t=D.fall,playing=false,kind='event',view='face',follow=true,speed=1,raf=0,last=0,range=[0,D.end],cur=-1,dirty=true
let v3=(...x)=>new THREE.Vector3(...x), q1=new THREE.Quaternion(),v1=v3(),v2=v3()
const pi= Math.PI
function palette(n){
 if(n<8)return n==0||n==7?0x495861:n%2==1?0xe37627:0xd7e0e3
 if(n<17)return [11,13,16].includes(n)?0x515f6b:n===8?0xd3dadc:0x9caab3
 return [0x188f83,0xe19335,0xd5c4a2,0x476fab][n-17]
}
function pose(node,a,k=0){node.position.fromArray(a,k);node.quaternion.fromArray(a,k+3).normalize()}
function basic(color,options={}){
 return new THREE.MeshStandardMaterial({color,metalness:.20,roughness:.48,...options})
}
function box(s,p,c){
 let node=new THREE.Mesh(new THREE.BoxGeometry(...s),basic(c));node.position.set(...p);desk.add(node);return node
}
let keyCanvas=$('world').appendChild(document.createElement('canvas'))
keyCanvas.style.display='none'
const origin=v3(...D.socket.slice(0,3))
function setupScene(){
 renderer=new THREE.WebGLRenderer({antialias:true,alpha:true,powerPreference:'high-performance'})
 renderer.setPixelRatio(Math.min(1.65,devicePixelRatio||1))
 renderer.localClippingEnabled=true
 renderer.outputColorSpace=THREE.SRGBColorSpace
 $('world').appendChild(renderer.domElement)
 scene=new THREE.Scene()
 camera=new THREE.PerspectiveCamera(31,1,.25,12000)
 camera.up.set(0,0,1)
 orbit=new OrbitControls(camera,renderer.domElement)
 orbit.addEventListener('change',()=>{dirty=true;request()})
 orbit.enableDamping=false
 orbit.minDistance=20;orbit.maxDistance=4200;orbit.maxPolarAngle=Math.PI*.98
 scene.add(new THREE.HemisphereLight(0xffffff,0xb7c3d6,1.56))
 for(let [x,y,z,i] of [[1,-1,1.5,2.05],[-.2,1,.7,1.3],[-1,-.55,-.15,.65]]){
  let l=new THREE.DirectionalLight(0xfffbf3,i);l.position.set(x,y,z);scene.add(l)
 }
 desk=new THREE.Group();scene.add(desk)
 box([800,900,80],[550,0,D.table-40],0xc8d4d7)
 box([110,110,40],[550,185,220],0x97adb4)
 box([316,318,120],[0,0,-60],0x8199a4)
 let grid=new THREE.GridHelper(800,16,0x8fa8ae,0xb2c5c8)
 grid.rotation.x=Math.PI/2;grid.position.set(550,0,D.table+.025);grid.material.depthWrite=false;desk.add(grid)
 for(let [x,y] of [[210,385],[210,-385],[890,385],[890,-385]])box([60,60,810],[x,y,D.table-485],0x91a3ac)
 clip=new THREE.Plane(v3(-1,0,0),origin.x)
 for(let [i,id]of D.names.entries()){
  const {lo,scale,v,f}=D.shapes[id]
  let src=new Uint16Array(data,v[0],v[1]*3), pos=new Float32Array(src.length)
  for(let j=0;j<pos.length;j++)pos[j]=lo[j%3]+scale[j%3]*src[j]
  let faces=new (v[1]<65536?Uint16Array:Uint32Array)(data,f[0],f[1]*3)
  let g=new THREE.BufferGeometry()
  g.setAttribute('position',new THREE.BufferAttribute(pos,3));g.setIndex(new THREE.BufferAttribute(faces,1))
  g.computeVertexNormals();g.computeBoundingSphere()
  let material=basic(palette(i),{side:THREE.DoubleSide,metalness:i>=17?.29:.16,roughness:i>=17?.39:.52})
  let mesh=new THREE.Mesh(g,material);mesh.name=id;models.push(mesh);scene.add(mesh)
  if(i===20)pose(mesh,D.socket)
 }
 root=models[17]
 // A captured cable direction with the same 250 mm near-end route as the clearance check.
 const path=new THREE.CatmullRomCurve3(D.cable.map(p=>v3(...p)))
 const hose=new THREE.Mesh(new THREE.TubeGeometry(path,90,5,14,false),basic(0x374655,{roughness:.78}))
 hose.name='lead';root.add(hose)
 // A zero-thickness witness mark, a visual guide only, rotates with the measured hinge state.
 let witness=new THREE.Mesh(new THREE.CylinderGeometry(23.7,23.7,9,8,1,true,-.033,.066),basic(0x56381e))
 witness.rotation.x=Math.PI/2;witness.position.z=-14;models[18].add(witness)
 look=v3()
 resize()
}
function sampleKinematics(){
 let i=Q.at(t),j=Math.min(i+1,Q.n-1)
 let f=i===j?0:clamp((t-Q.v(i))/(Q.v(j)-Q.v(i)),0,1)
 for(let k=0;k<19;k++){
  let m=models[k],off=1+k*7
  pose(m,Q.a,i*Q.s+off)
  m.position.lerp(v1.fromArray(Q.a,j*Q.s+off),f)
  m.quaternion.slerp(q1.fromArray(Q.a,j*Q.s+off+3).normalize(),f)
 }
 models[19].position.copy(root.position);models[19].quaternion.copy(root.quaternion)
}
function chooseView(mode,reset=true){
 view=failed3d?'key':mode
 for(let b of $('views').children)b.setAttribute('aria-pressed',String(b.dataset.view===view))
 let key=view==='key'
 keyCanvas.style.display=key?'block':'none'
 $('world').parentElement.querySelector('.ghost').textContent=key?'键前缘投影 · 仅后验':'拖动旋转 · 滚轮缩放'
 if(renderer)renderer.domElement.style.display=key?'none':'block'
 if(!key){
  sampleKinematics()
  const cut=view==='cut',hand=view==='hand',all=view==='whole'
  desk.visible=!cut
  models.forEach((m,i)=>{
    m.visible=all||hand&&i>=6||view==='face'&&i>=9||cut&&i>=17
    if(i>=17){m.material.clippingPlanes=cut?[clip]:null;m.material.needsUpdate=true}
  })
  root.children[0].visible=!cut;models[18].children[0].visible=!cut
  let u=all?[315,0,555]:hand?[0,0,70]:cut?[0,0,6]:[0,0,11]
  look.set(...u)
  let aim=all?look.clone():root.position.clone().add(look)
  if(reset) {
   let h=Math.max(1,1.13/camera.aspect)
   let eye=(all?v3(1460,-1640,755):hand?v3(275,-316,155):cut?v3(116,-26,10):v3(124,-128,57)).multiplyScalar(h)
   orbit.target.copy(aim);camera.position.copy(aim).add(eye);orbit.update()
  }
  v2.copy(root.position)
 }
 dirty=true;request()
}
function request(){if(!raf)raf=requestAnimationFrame(draw)}
function resize(){
 const r=$('world').getBoundingClientRect()
 if(renderer){renderer.setSize(r.width,r.height,false);camera.aspect=r.width/r.height;camera.updateProjectionMatrix()}
 dirty=true;request()
}
function render3d(){
 if(view==='key'){keyFace();return}
 sampleKinematics()
 if(view!=='whole'){
  const delta=v1.subVectors(root.position,v2)
  orbit.target.add(delta);camera.position.add(delta);v2.copy(root.position)
 }
 if(view==='cut'){
  const d=v1.subVectors(orbit.target,camera.position);d.z=0
  if(d.lengthSq()<1e-6)d.set(-1,0,0)
  clip.setFromNormalAndCoplanarPoint(d.normalize(),root.position)
 }
 renderer.render(scene,camera)
}
