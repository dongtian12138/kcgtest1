// Offline smoke test for an unzipped Viewer or Models archive.
const {chromium}=require('playwright'),assert=require('node:assert/strict'),fs=require('fs'),path=require('path'),{pathToFileURL}=require('url')
const root=path.resolve(process.argv[2]),out=path.resolve(process.argv[3])
fs.mkdirSync(out,{recursive:true})
;(async()=>{
 const b=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--disable-background-networking','--enable-unsafe-swiftshader']})
 const errors=[],external=[],tests=[]
 try{
  const t=await b.newPage({viewport:{width:1280,height:960},deviceScaleFactor:1,offline:true})
  t.setDefaultTimeout(120000)
  t.on('pageerror',e=>errors.push(e.message))
  t.on('request',q=>{if(/^https?:/.test(q.url()))external.push(q.url())})
  async function visit(name,rule){
   await t.goto(pathToFileURL(path.join(root,name)).href,{waitUntil:'load'})
   await t.waitForSelector(rule)
   const bad=await t.evaluate(()=>document.body.innerText.match(/undefined|NaN|Infinity/g))
   assert(!bad,name+' invalid text')
   tests.push(name)
   console.log('ready',name)
  }
  async function size(w,h){
   await t.setViewportSize({width:w,height:h})
   const overflow=await t.evaluate(()=>document.documentElement.scrollWidth-innerWidth)
   assert.equal(overflow,0)
  }
  for(const name of ['打开模型.html','装配接口/接触与装配核验.html','装配接口/双环境核验.html','装配接口/止推修正核验.html','装配接口/止推对照.html']){
   await visit(name,'body')
   for(const w of [1280,390,1280])await size(w,888)
   const refs=await t.evaluate(()=>[...document.querySelectorAll('a[href],img[src]')].map(el=>el.getAttribute('href')||el.getAttribute('src')))
   for(const file of refs)if(!/^(#|https:|data:)/.test(file))assert(fs.existsSync(path.resolve(root,path.dirname(name),decodeURIComponent(file.split('?')[0]))),file)
   if(name.endsWith('止推修正核验.html')){
    assert.equal(await t.locator('#detail a.link').count(),0)
    await t.selectOption('#pick','C_L09')
    assert((await t.innerText('#detail')).includes('内部止推面'))
    assert((await t.innerText('h1')).includes('修正止推接触后'))
   }
   if(name.endsWith('止推对照.html')){
    for(const item of ['te','c']){
     await t.locator('#'+item).click()
     assert.equal(await t.locator('#values tr').count(),12)
     assert((await t.innerText('#case')).includes(item==='te'?'TE':'J599'))
     await t.locator('#scale').click()
     assert.equal(await t.locator('#scale').getAttribute('aria-pressed'),'true')
     await t.locator('#slide').press('End')
     assert.equal((await t.innerText('#values')).includes('—'),item==='te')
    }
   }
   if(name.endsWith('双环境核验.html')){
    assert.equal(await t.locator('#detail a.link').count(),0)
    await t.selectOption('#pick','TE_L03')
    await t.locator('#window button').getByText('100 ms',{exact:true}).click()
    assert((await t.innerText('#detail')).includes('24.17'))
    await t.selectOption('#pick','TE_L05')
    await t.locator('#detail summary').getByText('旋进与螺纹相位',{exact:true}).click()
    assert((await t.innerText('#detail')).includes('0.57°'))
   }
  }
  await visit('装配接口/双向转动.html','html[data-active]')
  for(const w of [1280,390,1280])await size(w,912)
  for(const v of await t.locator('#variants button').all()){
   if(await v.isDisabled())continue
   await v.click()
   for(let j=0;j<3;j++){
    const h=t.locator('#rates button').nth(j)
    if(await h.isDisabled())continue
    await h.click()
    for(const index of [1,0]){
     await t.locator('#directions button').nth(index).click()
     const count=await t.locator('#events button').count()
     assert.equal(count,Number.parseInt(await t.locator('#counts .number').first().textContent()))
     if(count){
      await t.locator('#events button').last().click()
      assert(await t.isEnabled('#whole'))
      assert(!(await t.textContent('#state')).includes('NaN'))
      await t.locator('#whole').click()
     }
    }
   }
  }
  await visit('J599-S3/视图/J599_三次卡顿.html','#grid')
  for(const c of 'ABC'){
   await t.locator('[data-c='+c+']').click()
   for(const m of ['tighten','all','loosen']){
    await t.locator('[data-m='+m+']').click()
    assert.equal(await t.locator('#grid tr').count(),7)
   }
  }
  for(const [k,name]of [['J599','J599-S3/视图/J599_结构与装配.html'],['TE','TE-D38999-J35-M3/视图/M3_结构与装配.html']]){
   await visit(name,'html[data-ready="1"]')
   if(k==='J599')for(const variant of 'BCA')await t.locator('button[data-build="'+variant+'"]').click()
   for(const mode of ['cut','lock','rig','pair']){
    await t.locator('button[data-mode="'+mode+'"]').click()
    assert.equal(await t.getAttribute('nav [aria-pressed=true]','data-mode'),mode)
    if(mode==='cut'||mode==='pair')await t.screenshot({path:path.join(out,k+'-'+mode+'.png')})
   }
  }
  assert.deepEqual(errors,[])
  assert.deepEqual(external,[])
  fs.writeFileSync(path.join(out,'浏览核验.json'),JSON.stringify({tests,errors,external},null,2))
  console.log('PASS',tests.length)
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
