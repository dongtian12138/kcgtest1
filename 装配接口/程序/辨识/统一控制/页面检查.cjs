const {chromium}=require('playwright'),assert=require('assert'),path=require('path'),fs=require('fs'),{pathToFileURL}=require('url')
;(async()=>{
 const [file,out]=process.argv.slice(2);fs.mkdirSync(out,{recursive:true});const c=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--no-sandbox','--disable-dev-shm-usage']})
 try{
  const p=await c.newPage({offline:true,viewport:{width:1360,height:920}})
  const errs=[];p.on('pageerror',e=>errs.push(String(e)));p.on('request',r=>{if(r.url().startsWith('http'))errs.push(r.url())})
  await p.goto(pathToFileURL(path.resolve(file)).href);await p.waitForSelector('#cases .tile',{timeout:6500})
  assert.equal(await p.locator('#cases .tile').count(),3)
  if(await p.locator('#summary button').count()){
   await p.locator('#summary button').click()
   assert((await p.locator('#launch').innerText()).includes('新增来料'))
   await p.locator('#methods button').first().click()
  }
  const n=await p.locator('#methods button').count();assert(n>=2)
  for(let i=n-1;i>=0;i--){
    const label=await p.locator('#methods button').nth(i).innerText()
    const extra=label.includes('新增来料')
    await p.locator('#methods button').nth(i).click()
    assert.equal(await p.locator('#params tbody tr').count(),7)
    const size=await p.locator('#tbl tbody tr').count();assert(extra?size<=2:size===3)
    for(let j=0;j<size;j++){
      await p.locator('#cases button').nth(j).click();assert((await p.locator('#detail h2').innerText()).startsWith(extra?['A13','A17'][j]:['A01','A05','A09'][j]))
      if(await p.locator('#stepIndex').count()){
        const a=p.locator('#actionName')
        await p.locator('#stepIndex').press('Home')
        assert((await a.innerText()).endsWith('动作 13'))
        await p.locator('#after').click();assert((await a.innerText()).endsWith('动作 28'))
        await p.locator('#before').click();assert((await a.innerText()).endsWith('动作 13'))
        await p.locator('#most').click()
        assert.equal(await p.locator('#reading strong').count(),4)
        if(extra)await p.locator('.proofset').screenshot({path:path.join(out,'旋转'+j+'.png')})
        if(extra&&j===1)await p.locator('#detail').screenshot({path:path.join(out,'复证.png')})
      }
      if(await p.locator('#scrub').count()){
        await p.locator('#scrub').focus();await p.keyboard.press('Home')
        assert.equal((await p.locator('#window').textContent()),'0.00–0.25 s')
        const a=await p.locator('#loadDot0').getAttribute('cx');assert.equal(Number(a),54)
        await p.keyboard.press('End')
        assert.equal((await p.locator('#window').textContent()),'59.75–60.00 s')
        assert.equal(Number(await p.locator('#loadDot1').getAttribute('cx')),444)
        if(i===0&&j===0){
          await p.locator('.loadpair').screenshot({path:path.join(out,'载荷.png')})
        }
      }
      const links=await p.locator('a').evaluateAll(xs=>xs.map(x=>x.href))
      for(let u of links)if(u.startsWith('file:'))assert(fs.existsSync(decodeURIComponent(new URL(u).pathname)),u)
      assert(!/undefined|NaN/.test(await p.locator('main').innerText()))
    }
    assert((await p.locator('#launch').innerText()).includes(label.startsWith('V7')?'2 套':'1 套'))
  }
  fs.mkdirSync(out,{recursive:true});await p.locator('#cases button').first().click();await p.evaluate(()=>window.scrollTo(0,0))
  await p.screenshot({path:path.join(out,'首页.png')});await p.setViewportSize({width:390,height:812})
  for(let i=0;i<n;i++){
   await p.locator('#methods button').nth(i).click()
   const cards=p.locator('#cases button')
   for(let k=0;k<await cards.count();k++){
    await cards.nth(k).click()
    await p.locator('details').evaluateAll(xs=>xs.forEach(e=>e.open=true))
    assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
   }
  }
  assert.deepEqual(errs,[]);console.log('passed on desktop and phone',file)
 }finally{await c.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
