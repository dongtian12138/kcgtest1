const {chromium}=require('playwright'),fs=require('fs'),path=require('path'),{pathToFileURL,fileURLToPath}=require('url'),assert=require('assert')
const root=path.resolve(__dirname,'..')
const destination=path.join(root,'构建','界面')
fs.mkdirSync(destination,{recursive:true})
;(async()=>{
 let file=path.resolve(process.argv[2]||path.join(root,'打开模型.html'))
 const browser=await chromium.launch({executablePath:process.env.J599_CHROME||'/usr/bin/google-chrome',args:['--no-sandbox','--disable-dev-shm-usage','--disable-background-networking'],headless:true})
 try{
  let report=[]
  for(const width of [1400,820,700,390,320]){
   const p=await browser.newPage({viewport:{width,height:width<735?780:1000},deviceScaleFactor:width>=800?.74:1})
   const errors=[],net=[]
   p.on('pageerror',e=>errors.push(e.message))
   p.on('request',r=>{if(r.url().startsWith('http'))net.push(r.url())})
   await p.route('http*://**/*',r=>r.abort())
   await p.goto(pathToFileURL(file).href)
   let s=await p.evaluate(async()=>{
     await document.fonts.ready
     await Promise.all([...document.images].map(i=>i.decode()))
     return {w:innerWidth,size:document.body.scrollWidth,height:document.body.scrollHeight,links:[...document.querySelectorAll('a')].map(a=>a.href)}
   })
   assert.strictEqual(s.size,s.w)
   for(let k of s.links){
     if(k.startsWith('file:'))assert(fs.statSync(fileURLToPath(k)).size>0,k)
     else assert(k.startsWith('https://github.com/dongtian12138/kcgtest1/'),k)
   }
   await p.screenshot({path:path.join(destination,'总览-'+width+'.png'),fullPage:true})
   assert.deepStrictEqual(errors,[]);assert.deepStrictEqual(net,[])
   report.push({...s,links:s.links.length})
   await p.close()
  }
  console.log(report)
  if(!process.argv[2])fs.writeFileSync(path.join(root,'验证/入口.json'),JSON.stringify(report,null,2))
 }finally{await browser.close()}
})()
