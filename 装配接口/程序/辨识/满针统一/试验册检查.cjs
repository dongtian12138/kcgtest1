const path=require('node:path'),{pathToFileURL}=require('node:url'),fs=require('node:fs'),assert=require('node:assert/strict'),{chromium}=require('playwright')
const base=path.resolve(process.argv[2]),folder=path.resolve(process.argv[3]),file=pathToFileURL(path.join(base,'满针验证.html')).href
const errors=[],unexpected=[]
;(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-background-networking','--disable-gpu','--disable-dev-shm-usage']})
 try{
 fs.mkdirSync(folder,{recursive:true})
 const page=await browser.newPage({offline:true,viewport:{width:1350,height:960}})
 page.on('request',r=>{if(r.url()!==file)unexpected.push(r.url())})
 page.on('pageerror',e=>errors.push(e.message))
 await page.goto(file);const n=await page.locator('#cases tr').count();assert.ok(n>0)
 for(let i=0;i<n;i++){
  await page.locator('#cases tr').nth(i).click()
  const a=await page.evaluate(()=>({id:document.querySelector('#current').textContent.split('　')[0],count:document.querySelector('#loads').rows.length,hasVideo:!document.querySelector('#play').hidden,hasChart:!document.querySelector('#steps').hidden,mid:document.querySelector('#sel').value}))
  assert.equal(a.count,3)
  if(a.hasVideo){assert.ok(fs.existsSync(path.join(base,'回放数据',a.id+'.js')));assert.equal(new URL(await page.locator('#play').evaluate(a=>a.href)).searchParams.get('case'),a.id)}
  if(a.hasChart&&a.mid>0){
   await page.click('#prev');assert.equal(+(await page.inputValue('#sel')),a.mid-1)
   await page.click('#next');assert.equal(await page.inputValue('#sel'),a.mid)
   await page.locator('svg').click({position:{x:76,y:50}});assert.ok(+(await page.inputValue('#sel'))<a.mid)
  }
 }
 await page.locator('#cases tr').first().click()
 for(const width of [1350,391]){
  await page.setViewportSize({width,height:900})
  const content=await page.evaluate(()=>document.documentElement.scrollWidth)
  assert.ok(content<=width)
  await page.screenshot({path:path.join(folder,'总览'+width+'.png'),fullPage:true})
 }
 assert.deepEqual(errors,[]);assert.deepEqual(unexpected,[]);console.log(n,'verified cases, 2 widths, no network')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
