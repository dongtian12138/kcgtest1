const {chromium}=require('playwright'),fs=require('fs'),path=require('path'),assert=require('assert')
const {pathToFileURL,fileURLToPath}=require('url')
const root=path.resolve(__dirname,'../..'),preview=process.argv.includes('--preview')
const file=path.join(root,preview?'构建/试览':'','接触与装配核验.html')
const out=path.join(root,'构建/界面')
;(async()=>{
 const browser=await chromium.launch({executablePath:process.env.J599_CHROME||'/usr/bin/google-chrome',headless:true,args:['--disable-background-networking','--disable-dev-shm-usage','--no-sandbox']})
 try{
  const p=await browser.newPage({viewport:{width:1360,height:948},deviceScaleFactor:.8})
  const errors=[],requests=[],checks=[]
  p.on('pageerror',q=>errors.push(q.message))
  p.on('request',r=>{if(r.url().startsWith('http'))requests.push(r.url())})
  await p.goto(pathToFileURL(file).toString())
  assert.deepEqual(errors,[]);assert.equal(await p.locator('#cases tr').count(),8)
  for(const k of await p.evaluate(()=>Array.from(document.links,x=>x.href))){
    if(k.startsWith('file:'))assert(fs.statSync(fileURLToPath(k)).size>0)
  }
  for(const width of [1360,768,390,320]){
    await p.setViewportSize({width,height:width>800?920:822})
    await p.emulateMedia({colorScheme:width==390?'dark':'light'})
    for(const k of ['A','B','C','TE']){
      await p.locator('[data-k='+k+']').click()
      const h=await p.locator('#hz option').evaluateAll(x=>x.map(o=>o.value))
      if(!preview)assert.deepEqual(h,['7680','15360','30720'])
      for(const q of h){
       await p.locator('#hz').selectOption(q)
       assert.equal(await p.locator('#rates tr.active').count(),1)
       const n=await p.evaluate(()=>ref.loosen?.in_travel||0)
       for(let j=1;j<=n;j++){
         await p.getByRole('button',{name:'近停 '+j,exact:true}).click()
         assert((await p.locator('#station').textContent()).includes('第 '+j+' 次'))
       }
       assert.equal(await p.locator('#laws tr').count(),6)
       assert.equal(await p.locator('#zones tr').count(),4)
       const info=await p.evaluate(()=>({model:key,hz:frequency,raw:ref.record_sha,bouts:ref.loosen?.in_travel,
         width:innerWidth,overflow:document.body.scrollWidth-innerWidth,plot:document.getElementById('graph').clientWidth}))
       assert.equal(info.model,k);assert.equal(Number(info.hz),+q);assert(info.overflow<=1&&info.plot>190)
       checks.push(info)
      }
    }
    for(let i=0;i<8;i++){
      await p.locator('#cases button').nth(i).click();assert.equal(await p.locator('#cases tr.active').count(),1)
      assert((await p.locator('#single h3').textContent()).startsWith((await p.locator('#cases button').nth(i).textContent()).split(' ')[0]))
    }
    await p.locator('[data-id="2042_local"]').click()
    await p.locator('[data-k=A]').click()
    await p.locator('#hz').selectOption('7680')
    for(const f of ['7','1','6','2','4','5'])await p.locator('#field').selectOption(f)
    await p.getByRole('button',{name:'近停 2',exact:true}).click()
    await p.evaluate(()=>scrollTo(0,0))
    await p.screenshot({path:path.join(out,'实测边界-'+width+'.png'),fullPage:true})
  }
  assert.deepEqual(errors,[]);assert.deepEqual(requests,[])
  if(!preview)fs.writeFileSync(path.join(root,'验证/压力/核验/界面检查.json'),JSON.stringify({checks,errors,requests},null,2)+'\n')
  console.log('verified combinations',checks.length)
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
