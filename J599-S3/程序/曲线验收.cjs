const {chromium}=require('playwright'),assert=require('assert'),fs=require('fs'),path=require('path'),{pathToFileURL}=require('url')
const root=path.resolve(__dirname,'..')
const file=path.join(root,'视图/J599_三次卡顿.html')
;(async()=>{
 const b=await chromium.launch({executablePath:process.env.J599_CHROME||'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--disable-background-networking']})
 try{
  const p=await b.newPage({viewport:{width:1360,height:884}}),errors=[],traffic=[],runs=[]
  p.on('pageerror',e=>errors.push(e.message));p.on('request',r=>{if(r.url().startsWith('http'))traffic.push(r.url())})
  await p.goto(pathToFileURL(file).toString())
  for(const [width,scheme]of [[1360,'light'],[768,'light'],[390,'dark'],[320,'light']]){
   await p.setViewportSize({width,height:width===1360?1020:829});await p.emulateMedia({colorScheme:scheme})
   let checked=0
   for(const c of 'ABC'){
    await p.locator('[data-c='+c+']').click()
    for(const m of ['loosen','all','tighten']){
     await p.locator('[data-m='+m+']').click()
     let delta=await p.evaluate(()=>document.documentElement.scrollWidth-innerWidth)
     assert(delta<=1);assert.equal(await p.locator('#variants tr').count(),5)
     assert.equal(await p.locator('#grid tr').count(),7)
     if(m==='loosen'){
      if(c==='A'){
       await p.getByRole('button',{name:'密封阻力'}).click()
       assert((await p.locator('#eventName').textContent()).includes('密封退出'))
      }
      for(let j=1;j<=3;j++){
       await p.getByRole('button',{name:'第 '+j+' 次'}).click()
       assert((await p.locator('#eventName').textContent()).startsWith('第 '+j+' 次'))
       if(j===2&&c==='A'){
        await p.evaluate(()=>scrollTo(0,0))
        await p.screenshot({path:path.join(root,'构建','s3-'+width+'.png'),fullPage:true})
       }
       checked++
      }
      await p.getByRole('button',{name:'螺纹已脱开'}).click()
      assert((await p.locator('#eventName').textContent()).includes('已脱离'))
     }
    }
   }
   const seen=await p.locator('#now').textContent()
   await p.locator('#play').click()
   await p.waitForFunction(s=>document.getElementById('now').textContent!==s,seen)
   await p.locator('#play').click()
   runs.push({width,scheme,checked})
  }
  assert.deepEqual(errors,[]);assert.deepEqual(traffic,[])
  const record={browser:b.version(),runs,errors,traffic}
  fs.writeFileSync(path.join(root,'验证','曲线验收.json'),JSON.stringify(record,null,2)+'\n')
  console.log(record)
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
