const {chromium}=require('playwright')
const fs=require('fs'),path=require('path'),assert=require('node:assert/strict'),{pathToFileURL}=require('url')
const ad=path.resolve(__dirname,'../../..'),dest=path.resolve(process.argv[2])
fs.mkdirSync(dest,{recursive:true})
;(async()=>{
 const b=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--disable-background-networking','--disable-gpu']})
 const checks=[],errors=[]
 try{
  const tab=await b.newPage({offline:true,viewport:{width:1280,height:940}})
  tab.on('pageerror',e=>errors.push(e.message))
  tab.on('request',e=>{if(/^http/.test(e.url()))errors.push(e.url())})
  tab.setDefaultTimeout(45000)
  await tab.goto(pathToFileURL(path.join(ad,'双向转动.html')).href)
  await tab.waitForSelector('html[data-active]')
  for(const width of [1280,390]){
    await tab.setViewportSize({width,height:930})
    assert.equal(await tab.evaluate(()=>document.body.scrollWidth-innerWidth),0)
    await tab.screenshot({path:path.join(dest,'整圈-'+width+'.png'),fullPage:true})
  }
  await tab.setViewportSize({width:1280,height:940})
  const cfg=JSON.parse(fs.readFileSync(path.join(ad,fs.existsSync(path.join(ad,'验证/L定版/台架显示.json'))?'验证/L定版/台架显示.json':'验证/L整程/台架显示.json'),'utf8'))
  for(const r of cfg.checked){
    await tab.locator('#variants button').nth(['A','B','C','TE'].indexOf(r.model)).click()
    await tab.locator('#rates button').nth([7680,15360,30720].indexOf(r.hz)).click()
    for(const name of ['tighten','loosen']){
      await tab.locator('#directions button').nth(name==='tighten'?1:0).click()
      const id=r.model+'-'+r.hz+'-'+name
      assert.equal(await tab.getAttribute('html','data-active'),id)
      const events=tab.locator('#events button'),n=await events.count()
      assert.equal(n,name==='tighten'?r.in_motion_tight:r.in_motion_release)
      for(let k=0;k<n;k++){
       await events.nth(k).click()
       const s=await tab.evaluate(()=>({low:+document.querySelector('#clock').min,high:+document.querySelector('#clock').max,value:+document.querySelector('#clock').value,values:document.querySelector('#state').innerText}))
       assert(s.high>s.value&&s.value>s.low&&!s.values.includes('NaN'))
       if(k===1&&r.hz===7680)await tab.screenshot({path:path.join(dest,r.model+'-局部.png'),fullPage:true})
      }
      if(n)await tab.locator('#whole').click()
      await tab.locator('#clock').press('Home')
      await tab.locator('#toggle').click()
      await tab.waitForFunction(()=>Number(document.querySelector('#clock').value)>0)
      await tab.locator('#toggle').click()
      checks.push(id)
    }
  }
  assert(!errors.length)
  fs.writeFileSync(path.join(dest,'旋松复验.json'),JSON.stringify({checks,errors},null,2))
  console.log('PASS',checks.length)
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
