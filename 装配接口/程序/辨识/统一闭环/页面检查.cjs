const path=require('node:path'),fs=require('node:fs'),{pathToFileURL}=require('url'),assert=require('node:assert/strict')
const {chromium}=require('playwright')
const file=path.resolve(process.argv[2]),out=path.resolve(process.argv[3]),test=process.argv[4]||'offline'
const summary=[],errors=[]
const ids=['A_L01','A_L05','A_L09','A_L13','A_L17']
fs.mkdirSync(out,{recursive:true})
;(async()=>{
 const engine=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--disable-background-networking','--disable-gpu']})
 try{
 for(const width of [1366,390]){
 const p=await engine.newPage({viewport:{width,height:width>500?925:850},offline:true})
 p.on('pageerror',e=>errors.push(e.toString()))
 p.on('request',x=>{if(/^https?:/.test(x.url()))errors.push('external '+x.url())})
 p.setDefaultTimeout(4200)
 const u=pathToFileURL(file);u.searchParams.set('case','A_L13')
 await p.goto(u.href,{waitUntil:'load'})
 const title=()=>p.locator('#selection h2').textContent()
 assert.equal(await p.locator('#cases tr').count(),5)
 assert((await title()).startsWith("A13"))
 for(const i of [1,2,3,0]){
   await p.locator('#windows button').nth(i).click()
   assert.equal(await p.locator('#windows [aria-pressed="true"]').count(),1)
 }
 for(const i of [0,1,2,3,4]){
   const id=ids[i];await p.locator('#cases .case').nth(i).click()
   assert((await title()).startsWith(id.replace('_L','')))
   const visible=await p.locator('#player').isVisible()
   assert.equal(visible,test==='local')
   if(visible)assert.equal(await p.locator('#player').getAttribute('href'),'实手回放.html?case='+id+'&view=wrist')
   for(const tab of test==='layout'?[0]:[0,1,2,3]){
     await p.locator('#tabs button').nth(tab).click()
     if(!tab&&await p.locator('#slide').count()){
       await p.locator('#slide').press('Home')
       assert.match(await p.locator('#pos').textContent(),/^第 1 /)
       await p.locator('#slide').press('End')
     }
     const ok=await p.evaluate(()=>({t:document.querySelector('#body').innerText,
       over:document.body.scrollWidth-innerWidth,bad:[...document.querySelectorAll('svg path')].some(q=>/NaN|undefined/.test(q.getAttribute('d'))),
       n:document.querySelectorAll('article').length}))
     assert.equal(ok.n,3);assert(!ok.bad);assert.equal(ok.over,0);assert(!/NaN|undefined/.test(ok.t))
     if(i===4&&tab!==(width===390?3:-1))await p.screenshot({path:path.join(out,width+'-'+tab+'.png'),fullPage:true})
     summary.push([id,width,tab])
   }
 }
 await p.locator('.button').click()
 assert(await p.locator('details').evaluate(n=>n.open))
 await p.close()
 }
 assert.deepEqual(errors,[]);console.log('offline review passed',test,'interactions',summary.length)
 } finally{await engine.close()}
})().catch(e=>{console.error(e,errors);process.exitCode=1})
