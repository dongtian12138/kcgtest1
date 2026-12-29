const validator=require('gltf-validator'),fs=require('fs'),path=require('path')
const root=path.resolve(__dirname,'../..')
;(async()=>{
 let docs={}
 for(let name of ['J599_pair','J599_pair_socket_metal','J599_pair_full']){
  const data=fs.readFileSync(path.join(root,'模型/交换',name+'.glb'))
  const r=await validator.validateBytes(new Uint8Array(data),{maxIssues:50,writeTimestamp:false})
  const json=JSON.parse(data.subarray(20,20+data.readUInt32LE(12)).toString('utf8'))
  let nodes=json.nodes.filter(n=>n.mesh!==undefined),ids=nodes.map(a=>a.extras.geometry),opt=ids.filter(k=>['S20_leaf','S20_hood','S20_sleeve'].includes(k)).length
  console.log(name,r.issues.numErrors,r.issues.numWarnings,nodes.length,opt)
  if(r.issues.numErrors||r.issues.numWarnings)console.log(r.issues.messages.slice(0,3))
  let pins=ids.filter(k=>k==='P26_pin').length, C=name.endsWith('_full')
  if(r.issues.numErrors>0||opt!==(name==='J599_pair'?0:384)||pins!==(C?128:0)||ids.filter(x=>x===(C?'P26_lip_full':'P26_lip')).length!==128||ids.includes(C?'P26_lip':'P26_lip_full'))throw Error('failed GLB')
  docs[name]={file_bytes:data.length,mesh_nodes:nodes.length,metal_nodes:opt,pins,validator:r.validatorVersion,errors:r.issues.numErrors,warnings:r.issues.numWarnings}
 }
 fs.writeFileSync(path.join(root,'验证/几何/glTF.json'),JSON.stringify(docs,null,2))
})()
