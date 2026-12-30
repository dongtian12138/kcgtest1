const {chromium}=require('playwright'),{pathToFileURL}=require('url'),path=require('path'),fs=require('fs'),assert=require('assert')
const root=path.resolve(process.argv[2]),dest=path.resolve(process.argv[3]);fs.mkdirSync(dest,{recursive:true})
const ids=JSON.parse(fs.readFileSync(path.join(root,'回放数据','目录.js'),'utf8').split('=',2)[1].trim().replace(/;$/,''))
;(async()=>{
const b=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--disable-dev-shm-usage','--no-sandbox','--disable-background-networking']})
const errors=[],shots=[]
try{
const p=await b.newPage({offline:true,deviceScaleFactor:1})
p.on('pageerror',v=>{console.error(v);errors.push(v.message)})
p.setDefaultTimeout(30000)
for(const size of [[1372,940],[922,880],[390,866]]){
 await p.setViewportSize({width:size[0],height:size[1]})
 await p.goto(pathToFileURL(path.join(root,'装配对照.html')).href,{waitUntil:'load'})
 await p.waitForSelector('#detail .signal')
 const r=await p.evaluate(()=>({entries:document.querySelectorAll('#pick option').length,diff:document.body.scrollWidth-innerWidth,labels:document.querySelectorAll('.matrix .key').length}))
 assert(r.entries===ids.length);assert.equal(r.diff,0);assert.equal(r.labels,8)
 await p.screenshot({path:path.join(dest,'对照-'+size[0]+'.png'),fullPage:true})
 shots.push({...r,width:size[0]})
 for(const q of ['100 ms','10 ms','1 ms','瞬时']){
  await p.locator('#window button').getByText(q,{exact:true}).click()
  assert((await p.textContent('#detail')).includes('三指合力峰值 · '+q))
 }
}
const ok=[]
for(const one of ids){
 await p.selectOption('#pick',one.id)
 const ref=await p.getAttribute('#detail .link','href')
 assert.equal(ref,'实手回放.html?case='+one.id)
 assert((await p.textContent('#detail')).includes(one.peak.toFixed(2)+' N'))
 assert(fs.existsSync(path.join(root,'回放数据',one.id+'.js')))
 ok.push(one.id)
}
assert.equal(errors.length,0)
fs.writeFileSync(path.join(dest,'结果表检查.json'),JSON.stringify({checked:ok,shots,errors},null,2))
console.log('Matrix',ok.length,shots)
}finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
