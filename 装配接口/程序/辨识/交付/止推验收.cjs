const path=require('path'),{pathToFileURL}=require('url'),assert=require('assert'),fs=require('fs')
const {chromium}=require('playwright')
const file=path.resolve(process.argv[2]),out=path.resolve(process.argv[3])
fs.mkdirSync(out,{recursive:true})
;(async()=>{
 const errors=[],readings=[]
 const b=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--disable-background-networking','--disable-extensions']})
 try{
  const p=await b.newPage({offline:true,deviceScaleFactor:1})
  p.on('pageerror',e=>errors.push(e.message))
  p.on('request',r=>{if(!(r.url().startsWith('file:')||r.url().startsWith('data:')))errors.push(r.url())})
  for(const [w,h]of [[1340,970],[390,840]]){
   await p.setViewportSize({width:w,height:h})
   await p.goto(pathToFileURL(file).href)
   for(const [k,tag]of [['c','J599'],['te','TE']]){
    await p.locator('#'+k).click()
    assert((await p.locator('#case').innerText()).includes(tag))
    assert.strictEqual(await p.locator('#values tr').count(),12)
    const max=Number(await p.locator('#slide').getAttribute('max'))
    assert(max>30000)
    const v=Number(await p.locator('#slide').inputValue())
    assert(v>0&&v<max)
    const hit=await p.locator('#values tr').first().innerText()
    assert(hit.includes('止推压力绝对误差和'))
    const width=await p.evaluate(()=>document.documentElement.scrollWidth)
    assert(width<=w+1,[w,width])
    await p.screenshot({path:path.join(out,k+'-'+w+'.png'),fullPage:w<500})
    await p.locator('#prev').click()
    assert.strictEqual(Number(await p.locator('#slide').inputValue()),v-1)
    await p.locator('#next').click()
    assert.strictEqual(Number(await p.locator('#slide').inputValue()),v)
    await p.locator('#scale').click();assert.equal(await p.locator('#scale').getAttribute('aria-pressed'),'true')
    for(let i=0;i<12;i++){
     await p.selectOption('#metric',String(i))
     assert.equal(await p.locator('#title').innerText(),await p.locator('#metric option:checked').innerText())
    }
    await p.locator('#slide').press('End')
    assert.strictEqual(Number(await p.locator('#slide').inputValue()),max)
    assert.strictEqual((await p.locator('#values').innerText()).includes('—'),k==='te')
    await p.locator('#worst').click();assert.strictEqual(Number(await p.locator('#slide').inputValue()),v)
    const graph=await p.locator('#plot').evaluate(n=>n.getContext('2d').getImageData(0,0,n.width,n.height).data.filter((x,i)=>i%4===3&&x>0).length)
    assert(graph>500)
    readings.push({w,k,v,hit,graph})
   }
  }
  assert.equal(errors.length,0)
  fs.writeFileSync(path.join(out,'检查.json'),JSON.stringify({errors,readings},null,2))
  console.log('offline',readings.length,readings.map(x=>x.hit))
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
