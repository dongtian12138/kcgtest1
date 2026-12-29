// Project the original 3-D tessellations into independently estimated calibrated views.
// No photo is loaded by the renderer. Source and result are displayed side by side in a separate file.
window.captureReference=function(r,longEdge=2220){
 const w=Math.round(r.w*Math.min(1,longEdge/Math.max(r.w,r.h))),h=Math.round(r.h*Math.min(1,longEdge/Math.max(r.w,r.h)))
 root.rotation.z=0
 const fx=r.f,cv=new THREE.PerspectiveCamera(2*Math.atan(.5*r.h/fx)/rad,w/h,1.,900.)
 const inverseY=new THREE.Matrix4().makeScale(1,-1,-1)
 for(const [g,key] of [[left,'plug'],[right,'socket']]){
   let fix=r[key];g.visible=Boolean(fix);g.matrixAutoUpdate=false
   if(!fix)continue
   const matrix=new THREE.Matrix4().set(...fix.flat())
   g.matrix.multiplyMatrices(inverseY,matrix)
   g.matrixWorldNeedsUpdate=true
 }
 const p=r.angle*rad,f=(p*L.count/TAU)%1,u=L.height*Math.min(f/L.broad_fraction,(1-f)/(1-L.broad_fraction))
 for(const slot of items){
   const {p:part,obj}=slot,n=part.name
   cutGroups(slot,false)
   obj.visible=!part.localCell&&!part.aux&&!n.endsWith('_collet')
   let rotate=['ring','wave','drive'].includes(part.group)
   obj.rotation.z=rotate?-p:0
   obj.position.set(0,0,n=='P26_moving'?-u:0.)
   deform(slot,r.number==2||r.number==3?13.7:-18.,p,u)
 }
 scene.updateMatrixWorld(true)
 rend.setPixelRatio(1);rend.setSize(w,h,false);rend.render(scene,cv)
 return canvas.toDataURL('image/png').split(',')[1]
}
