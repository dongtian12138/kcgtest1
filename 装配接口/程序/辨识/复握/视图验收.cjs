const {chromium}=require('playwright'),fs=require('fs'),path=require('path'),{pathToFileURL}=require('url'),assert=require('assert');
(async()=>{
 const [file,output]=process.argv.slice(2)
 const b=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--no-sandbox','--disable-dev-shm-usage']})
 try{
  const p=await b.newPage({viewport:{width:1240,height:980},offline:true})
  const errors=[];p.on('pageerror',e=>errors.push(String(e)));p.on('request',r=>{if(r.url().startsWith('http'))errors.push(r.url())})
  await p.goto(pathToFileURL(path.resolve(file)).href);await p.waitForSelector('#tabs button',{timeout:10000})
  assert.equal(await p.locator('#tabs button').count(),8)
  for(let n=7;n>=0;n--){await p.locator('#tabs button').nth(n).click();assert.equal(await p.locator('#chart svg rect').count(),6);assert((await p.locator('#trace tbody tr').count())>=20);assert(!/undefined|NaN/.test(await p.locator('main').innerText()))}
  for(let i=(await p.locator('#peaktools button').count())-1;i>=0;i--){
   await p.locator('#peaktools button').nth(i).click();assert.equal(await p.locator('#replaypeak tbody tr').count(),7)
  }
  for(let i of ['#jb','#ja']){
   await p.locator(i).click();assert.equal(await p.locator('#displacement tbody tr').count(),4);assert.equal(await p.locator('#load tbody tr').count(),2)
  }
  assert((await p.locator('#travel tbody tr').count())>=7)
  assert.equal(await p.locator('#reversal tbody tr').count(),8)
  assert((await p.locator('#limits').innerText()).includes('60°'))
  assert.equal(await p.locator('#gripcompare tbody tr').count(),3)
  assert.equal(await p.locator('#forceC tbody tr').count(),2)
  assert.equal(await p.locator('#turnC tbody tr').count(),4)
  assert.equal(await p.locator('#capC tbody tr').count(),9)
  assert.equal(await p.locator('#checkAll tbody tr').count(),4)
  assert.equal(await p.locator('#switchways tbody tr').count(),6)
  const span=await p.locator('#switchways').textContent()
  for(const datum of ['38.10','37.84','33.34','26.54'])assert(span.includes(datum))
  assert((await p.locator('#rollup').innerText()).includes('87.95'))
  assert((await p.locator('#forceTE tbody tr').count())>=2)
  assert.equal(await p.locator('#renew tbody tr').count(),4)
  assert.equal(await p.locator('#gaptools button').count(),6)
  for(let n of [0,1,2,3,5,4]){
   await p.locator('#gaptools button').nth(n).click()
   assert.equal(await p.locator('#seen .num').count(),3)
   assert.equal(await p.locator('#seen .num').nth(2).innerText(),[0,0,0,2,23,24][n]+' / 24')
  }
  const ids=await p.locator('#full button').count()
  assert.equal(await p.locator('#rollup tbody tr').count(),ids)
  for(let idx=ids-1;idx>=0;idx--){
   await p.locator('#full button').nth(idx).click()
   assert(!/undefined|NaN/.test(await p.locator('#full').innerText()))
   const a=await p.locator('#full a').getAttribute('href')
   assert(fs.existsSync(decodeURIComponent(new URL(a,p.url()).pathname)),a)
  }
  const links=await p.locator('a').evaluateAll(t=>t.map(el=>el.href))
  for(let h of links)assert(fs.existsSync(decodeURIComponent(new URL(h).pathname)),h)
  fs.mkdirSync(output,{recursive:true})
  await p.evaluate(()=>window.scrollTo(0,0))
  await p.screenshot({path:path.join(output,'对照.png'),fullPage:true})
  await p.setViewportSize({width:390,height:810});assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
  await p.locator('#tabs button').nth(6).click();await p.screenshot({path:path.join(output,'近握.png'),fullPage:true})
  assert.deepEqual(errors,[]);console.log('verified',file,links.length)
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
