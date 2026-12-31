const {chromium}=require('playwright'),assert=require('assert'),path=require('path'),fs=require('fs'),{pathToFileURL}=require('url')
;(async()=>{
 const [file,out]=process.argv.slice(2);const c=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--no-sandbox','--disable-dev-shm-usage']})
 try{
  const p=await c.newPage({offline:true,viewport:{width:1360,height:920}})
  const errs=[];p.on('pageerror',e=>errs.push(String(e)));p.on('request',r=>{if(r.url().startsWith('http'))errs.push(r.url())})
  await p.goto(pathToFileURL(path.resolve(file)).href);await p.waitForSelector('#cases .tile',{timeout:6500})
  assert.equal(await p.locator('#cases .tile').count(),3)
  for(let i of [1,0]){
    await p.locator('#methods button').nth(i).click()
    assert.equal(await p.locator('#params tbody tr').count(),7)
    assert.equal(await p.locator('#tbl tbody tr').count(),3)
    for(let j of [0,1,2]){
      await p.locator('#cases button').nth(j).click();assert((await p.locator('#detail h2').innerText()).startsWith(['A01','A05','A09'][j]))
      const links=await p.locator('a').evaluateAll(xs=>xs.map(x=>x.href))
      for(let u of links)if(u.startsWith('file:'))assert(fs.existsSync(decodeURIComponent(new URL(u).pathname)),u)
      assert(!/undefined|NaN/.test(await p.locator('main').innerText()))
    }
    assert((await p.locator('#launch').innerText()).includes(i===0?'1 套':'2 套'))
  }
  fs.mkdirSync(out,{recursive:true});await p.evaluate(()=>window.scrollTo(0,0))
  await p.screenshot({path:path.join(out,'首页.png')});await p.setViewportSize({width:390,height:812})
  await p.locator('#cases button').first().click()
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
  assert.deepEqual(errs,[]);console.log('passed on desktop and phone',file)
 }finally{await c.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
