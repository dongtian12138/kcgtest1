const choices = window.K_RUNS
function modelForQuery(){
  const saved=new URLSearchParams(location.search), key=saved.get('case')
  const exact=choices.find(r=>r.id===key)
  const hint=choices.find(r=>r.variant===saved.get('model'))
  return (exact||hint||choices.find(q=>q.variant==='C')||choices[0]).variant
}
const activeVariant=modelForQuery()
const labelsByModel={C:'J599 满针',TE:'TE 满针',A:'J599 无针空孔',B:'J599 无针装孔'}
let partConfig
async function connector(){
  if(models.length!==21)throw Error('机械臂和手部模型不匹配')
  await script('接头-'+activeVariant)
  const part=partConfig=window.J35_PARTS
  if(part.variant!==activeVariant||part.wiring.length!==32)throw Error('接头与工况不匹配')
  const raw=await inflate(part.geometry)
  for(let k=21;k<25;k++)models.push(group(scene))
  models[21].add(models[23])
  $('variant').textContent='L 差压复证 · '+part.label
  for(const b of part.parts){
    const I=b.n<65536?Uint16Array:Uint32Array,delta=new I(raw,b.fo,b.tri*3)
    const pos=new Uint16Array(raw,b.vo,b.n*3),vertices=new Float32Array(pos.length)
    for(let j=0;j<vertices.length;j++)vertices[j]=b.lo[j%3]+pos[j]*b.ds[j%3]
    let g=new T.BufferGeometry()
    g.setAttribute('position',new T.BufferAttribute(vertices,3))
    for(let i=1;i<delta.length;i++)delta[i]+=delta[i-1]
    g.setIndex(new T.BufferAttribute(delta,1));g.computeVertexNormals()
    const metallic=['aluminum','steel','copper','spring','contact'].includes(b.material)
    const material=mat(b.color,metallic?.57:.09,metallic?.30:.52)
    material.side=T.DoubleSide;material.clipShadows=true
    const n=b.instances.length
    let node
    if(n===1){
      node=mesh(models[b.parent],g,material,b.instances[0])
    }else{
      node=new T.InstancedMesh(g,material,n)
      for(const [i,p]of b.instances.entries())node.setMatrixAt(i,new T.Matrix4().makeTranslation(...p))
      node.instanceMatrix.needsUpdate=true
      models[b.parent].add(node)
    }
    node.castShadow=metallic&&!b.interior;node.receiveShadow=true
    node.name=b.name;node.userData.connector=true;node.userData.interior=b.interior
  }
  // Retain the original bench support. The red reference band is part of
  // the new connector CAD, so do not add a second marker at the M2 location.
  const support=group(models[24]);support.name='接座撑块';support.userData.bench=true
  box(support,[0,0,-29.233],[48,48,13],grey,1)
  for(const x of [-18.26,18.26])for(const y of [-18.26,18.26]){
     cyl(support,[x,y,-19.68],3,.2,steel,24);cyl(support,[x,y,-19.52],1.2,.15,coal,6)
  }
  document.body.dataset.cad=part.glb
  document.body.dataset.variant=part.variant
  document.body.dataset.mount=part.clamp_depth
  document.body.dataset.pinCount=part.parts.find(p=>p.name==='P26_pin')?.instances.length||0
}
function sectionMode(node,kind){
  for(const x of node.children){
    if(x.userData.bench)x.visible=kind!=='cut'
    if(x.userData.connector){
      x.visible=!x.userData.interior||['cut','join','root'].includes(kind)
      x.material.clippingPlanes=kind==='cut'?[clip]:[]
      x.material.needsUpdate=true
    }
  }
}
