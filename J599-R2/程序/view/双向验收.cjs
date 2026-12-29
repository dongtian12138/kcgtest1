const {chromium}=require('playwright'),fs=require('fs'),path=require('path'),{pathToFileURL}=require('url'),assert=require('assert')
const root=path.resolve(__dirname,'../..'),desk=path.join(root,'构建','界面检查')
fs.mkdirSync(desk,{recursive:true})
;(async()=>{
 const b=await chromium.launch({executablePath:process.env.J599_CHROME||'/usr/bin/google-chrome',args:['--no-sandbox','--disable-dev-shm-usage','--disable-background-networking'],headless:true})
 try{
 let p=await b.newPage({viewport:{width:1320,height:950},colorScheme:'light'})
 const errors=[],requests=[],screens=[]
 p.on('pageerror',e=>errors.push(e.message));p.on('request',r=>{if(r.url().startsWith('http'))requests.push(r.url())})
 await p.route('http*://**/*',r=>r.abort())
 await p.goto(pathToFileURL(path.join(root,'视图/J599_双向启停.html')).href)
 async function snap(name){
    await p.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))))
    let v=await p.evaluate(()=>({width:innerWidth,body:document.body.scrollWidth,panels:[...document.querySelectorAll('.summary')].map(e=>e.innerText),
          graphs:[...document.querySelectorAll('canvas')].map(e=>[e.width,e.height]),t:document.getElementById('stamp').textContent}))
    assert(v.body<=v.width&&v.graphs.length===3&&v.graphs.every(([w,h])=>w>200&&h>30))
    screens.push(v)
    await p.screenshot({path:path.join(desk,'双向'+name+'.png'),fullPage:true})
    return v
 }
 const start=await snap('默认')
 assert(start.panels[0].includes('0.654')&&start.panels[1].includes('19.9'))
 await p.locator('#play').click();await p.waitForFunction(()=>document.querySelector('#scrub').valueAsNumber>200)
 await p.locator('#play').click()
 await p.locator('#pose').selectOption('近照_')
 const photo=await snap('近照');assert(photo.panels[0].includes('-0.029')&&photo.panels[1].includes('19.9'))
 await p.locator('#pose').selectOption('')
 await p.locator('#damping').selectOption('10')
 await p.locator('[data-index="2"]').click()
 const b0=await snap('低阻尼');assert(b0.panels[0].includes('6.9')&&b0.panels[1].includes('30.3'))
 await p.locator('#variant').selectOption('C');await p.locator('[data-index="0"]').click()
 await p.setViewportSize({width:390,height:844});await p.emulateMedia({colorScheme:'dark'})
 const c0=await snap('满针');assert(c0.panels[1].includes('40.6'))
 await p.setViewportSize({width:320,height:730});await p.locator('[data-index="1"]').click()
 await p.locator('#damping').selectOption('30')
 await p.locator('#chart').click({position:{x:120,y:80}});await snap('窄屏')
 assert.deepStrictEqual(errors,[]);assert.deepStrictEqual(requests,[])
 fs.writeFileSync(path.join(root,'验证/几何/双向检视.json'),JSON.stringify({screens,errors,requests},null,2))
 console.log(screens.map(k=>[k.width,k.t]))
 }finally{await b.close()}
})()
