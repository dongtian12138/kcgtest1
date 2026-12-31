const {chromium}=require('playwright'),path=require('node:path'),fs=require('node:fs'),{pathToFileURL}=require('node:url'),assert=require('node:assert/strict')
;(async()=>{
const f=pathToFileURL(path.resolve(process.argv[2])).href,b=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-background-networking','--disable-gpu']})
try {
 for (const width of [1210,394]){
  const p=await b.newPage({offline:true,viewport:{width,height:980}}),fail=[]
  p.on('request',r=>{if(r.url()!==f)fail.push(r.url())});p.on('pageerror',e=>fail.push(String(e)))
  await p.goto(f)
  const btn=p.locator('nav button');assert.equal(await btn.count(),5)
  assert.equal(await p.locator('tbody tr').count(),3)
  for (let k=0;k<5;k++){
    await btn.nth(k).click();assert.equal(await btn.nth(k).getAttribute('aria-pressed'),'true')
    await p.locator('#time').press('End');const text=await p.locator('#probes').innerText()
    assert.ok(!text.includes('NaN')&&text.length>20)
    if(k===0)assert.ok(text.includes('-58.77')&&text.includes('-0.001'))
    assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1))
    await p.locator('#time').press('Home');assert.ok(await p.locator('#read').innerText().then(x=>x.includes('-1.000')))
  }
  await btn.first().click();await p.locator('#time').press('End')
  assert.deepEqual(fail,[]);fs.mkdirSync(process.argv[3],{recursive:true})
  await p.screenshot({path:path.join(process.argv[3],'松手-'+width+'.png'),fullPage:true})
  await p.close();console.log(width,'OK')
 }
}finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
