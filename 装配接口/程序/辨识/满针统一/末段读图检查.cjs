const assert=require('node:assert/strict'),{chromium}=require('playwright')
const fs=require('node:fs'),path=require('node:path'),{pathToFileURL,fileURLToPath}=require('node:url')
const [base,folder,doc]=process.argv.slice(2),file=pathToFileURL(path.join(base,'末段时序.html')).href
const report=JSON.parse(fs.readFileSync(doc)).series
;(async()=>{
 const br=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-gpu','--disable-dev-shm-usage','--disable-background-networking']})
 let buttons=0;const errors=[]
 try{
 const p=await br.newPage({offline:true,viewport:{width:1300,height:988}});fs.mkdirSync(folder,{recursive:true})
 p.on('request',r=>{if(r.url()!==file)errors.push(r.url())});p.on('pageerror',e=>errors.push(e.message))
 await p.goto(file);assert.deepEqual(errors,[])
 assert.equal(await p.locator('#cases option').count(),report.length)
 for(let i=0;i<report.length;++i){
  const r=report[i];await p.locator('#cases').selectOption(''+i)
  assert.equal(await p.locator('#flag').textContent(),r.state)
  assert.ok(fs.existsSync(fileURLToPath(await p.locator('#original').evaluate(a=>a.href))))
  for(let d=0;d<3;d++){
   await p.locator('#jump button').nth(d).click()
   const snap=await p.evaluate(k=>({f:document.querySelectorAll('#now b')[k].textContent,c:+document.querySelector('#cursor').value}),d)
   assert.equal(snap.f,r.high[d].toFixed(2)+' N');assert.equal(snap.c,Math.floor(r.peak_time[d]*240-1e-6));buttons++
  }
  await p.locator('#cursor').press('Home');assert.equal(await p.locator('#cursor').inputValue(),'0')
  await p.locator('#cursor').press('End');assert.equal(+await p.locator('#cursor').inputValue(),Math.ceil(r.steps/32)-1)
 }
 await p.locator('#cases').selectOption('0')
 for(const [width,height]of [[1300,980],[390,860]]){
   await p.setViewportSize({width,height});await p.locator('#jump button').nth(1).click()
   assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth))
   assert.ok(await p.locator('#plots').evaluate(x=>x.width>250&&x.height>=480))
   await p.screenshot({path:path.join(folder,'chart-'+width+'.png'),fullPage:true})
 }
 console.log('window and peak checks',report.length,buttons,'no external requests');assert.deepEqual(errors,[])
 }finally{await br.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
