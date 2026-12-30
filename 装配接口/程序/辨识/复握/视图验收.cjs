const {chromium}=require('playwright'),fs=require('fs'),path=require('path'),{pathToFileURL}=require('url'),assert=require('assert');
(async()=>{
 const [file,output]=process.argv.slice(2)
 const b=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--no-sandbox','--disable-dev-shm-usage']})
 try{
  const p=await b.newPage({viewport:{width:1240,height:980},offline:true})
  const errors=[];p.on('pageerror',e=>errors.push(String(e)));p.on('request',r=>{if(r.url().startsWith('http'))errors.push(r.url())})
  await p.goto(pathToFileURL(path.resolve(file)).href);await p.waitForSelector('#tabs button',{timeout:10000})
  assert.equal(await p.locator('#tabs button').count(),7)
  for(let n=6;n>=0;n--){await p.locator('#tabs button').nth(n).click();assert.equal(await p.locator('#chart svg rect').count(),6);assert((await p.locator('#trace tbody tr').count())>=20);assert(!/undefined|NaN/.test(await p.locator('main').innerText()))}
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
