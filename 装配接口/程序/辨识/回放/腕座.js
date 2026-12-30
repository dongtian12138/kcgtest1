// Wrist reference is a fixed child of iiwa_link_7 in the model. The
// hand is preserved at the original logged transform, including its camera.
const wristDatum=()=>V(0,0,47).applyQuaternion(models[8].quaternion).add(models[8].position)
function trackSite(){return view==='wrist'?wristDatum():models[21].position}
async function mountWrist(){
 const info=window.J35_WRIST
 if(!info||Math.abs(info.joint_mm-45)>.000001)throw Error('腕座几何缺失')
 const attr=models[8].children[0].geometry.getAttribute('position')
 const seat=new Float32Array(Uint8Array.from(atob(info.seat),c=>c.charCodeAt(0)).buffer)
 for(let i=0;i<seat.length;i+=4){
  const id=seat[i]
  if(id>=attr.count||Math.abs(attr.getZ(id)-seat[i+3])>.0025)throw Error('快换件顶点顺序不匹配')
  attr.setXYZ(id,seat[i+1],seat[i+2],seat[i+3])
 }
 attr.needsUpdate=true
 const payload=await inflate(info.geom),arm=group(models[8])
 arm.name='wrist_coupling'
 const coatings={housing:mat(0x8a9598,.58,.32),plate:mat(0xbac3c3,.65,.38),side:mat(0x8a9598,.58,.32),coupler:mat(0x627176,.56,.3)}
 for(const b of info.layers){
  const raw=new Float32Array(payload,b.offset,b.triangles*9)
  const g=new T.BufferGeometry()
  g.setAttribute('position',new T.BufferAttribute(raw,3))
  g.computeVertexNormals()
  const m=coatings[b.name]
  m.side=T.FrontSide
  const o=mesh(arm,toCreasedNormals(g,.5),m)
  o.name=b.name;o.castShadow=o.receiveShadow=true
 }
 mountGroup=arm
 document.body.dataset.wristMount='registered'
}
let mountGroup=null
function wristCameraBracket(){
 if(!mountGroup)return
 const old=mountGroup.getObjectByName('camera_bracket')
 if(old){mountGroup.remove(old);old.geometry.dispose()}
 // The camera transform comes from the selected trajectory. Flush with
 // its housing and with the annular face at 59 mm. No optical shift.
 const rim=z=>V(24,0,z).applyQuaternion(cameraAnchor.quaternion).add(cameraAnchor.position)
 let a=rim(-20),b=rim(-10)
 if(Math.abs(a.y)>.001||a.x>-95||b.x>-95)throw Error('腕部相机坐标不一致')
 const path=new T.Shape()
 path.moveTo(a.x,a.z);path.lineTo(-107,a.z);path.lineTo(-90,59);path.lineTo(-79.5,59)
 path.lineTo(-79.5,65);path.lineTo(-94,65);path.lineTo(-111,b.z);path.lineTo(b.x,b.z);path.closePath()
 const g=new T.ExtrudeGeometry(path,{depth:12,bevelEnabled:false}).translate(0,0,-6).rotateX(Math.PI/2)
 const foot=mesh(mountGroup,g,coal)
 foot.name='camera_bracket';foot.castShadow=foot.receiveShadow=true
}
function fixWrist(onFrame){
 const hand=models[8],link=models[7]
 // Avoid independently interpolating the fixed link and mounting plane.
 const predicted=V(0,0,-window.J35_WRIST.joint_mm).applyQuaternion(hand.quaternion).add(hand.position)
 if(onFrame&&(link.position.distanceTo(predicted)>.095||link.quaternion.angleTo(hand.quaternion)>.00016))
  throw Error('法兰与手掌刚接坐标不一致')
 link.position.copy(predicted);link.quaternion.copy(hand.quaternion)
 const separation=V(0,0,window.J35_WRIST.joint_mm).applyQuaternion(link.quaternion).add(link.position).distanceTo(hand.position)
 document.body.dataset.wristError=separation.toExponential(4)
}
