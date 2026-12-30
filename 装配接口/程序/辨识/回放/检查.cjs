const {chromium}=require('playwright'),path=require('path'),{pathToFileURL}=require('url'),fs=require('fs'),assert=require('assert')
const base=path.resolve(process.argv[2]),output=path.resolve(process.argv[3]),errors=[],external=[],records=[]
const ids=process.argv.slice(4)
const catalog=JSON.parse(fs.readFileSync(path.join(base,'回放数据','目录.js'),'utf8').split('=',2)[1].trim().replace(/;$/,''))
fs.mkdirSync(output,{recursive:true})
;(async()=>{
  const b=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--no-sandbox','--disable-dev-shm-usage','--disable-background-networking','--enable-unsafe-swiftshader','--use-angle=swiftshader','--disable-gpu-watchdog'],headless:true})
  try{
    const p=await b.newPage({viewport:{width:1340,height:870},deviceScaleFactor:1,offline:true})
    p.on('pageerror',e=>{console.error('page',e.message);errors.push(e.message)})
    p.on('console',m=>{if(m.type()==='error'){console.error(m.text().slice(0,270));errors.push(m.text().slice(0,170))}})
    p.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())})
    p.setDefaultTimeout(150000)
    async function wait(tag){
     await p.waitForFunction(x=>document.body.dataset.loaded===x||document.querySelector('#pending')?.textContent.includes('未能载入'),tag)
     assert.strictEqual(await p.getAttribute('body','data-loaded'),tag)
    }
    for(const id of ids){
      const row=catalog.find(x=>x.id===id);assert(row,id)
      const u=pathToFileURL(path.join(base,'实手回放.html'));u.searchParams.set('case',id);u.searchParams.set('view','wrist')
      await p.goto(u.href,{waitUntil:'domcontentloaded'});await wait(id)
      async function shot(v){
        await p.waitForFunction(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r(true)))))
        const info=await p.evaluate(()=>({variant:document.body.dataset.variant,track:document.body.dataset.loaded,station:document.body.dataset.orbit==='true',n:document.body.dataset.pinCount,channel:document.querySelector('#metric').options.length,source:document.body.dataset.cad,clipped:document.body.scrollWidth-innerWidth,phase:document.querySelector('#phase').textContent,status:document.querySelector('#result').textContent,geometry:window.K_GEOMETRY.shapes.length,lead:window.K_GEOMETRY.wiring.wired_xy_mm.length,w:document.querySelector('#viewer').width,h:document.querySelector('#viewer').height}))
        const wrist=await p.evaluate(()=>[document.body.dataset.wristMount,Number(document.body.dataset.wristError)])
        assert.equal(wrist[0],'registered');assert(wrist[1]<1.e-6);info.wristError=wrist[1]
        assert.equal(info.track,id);assert.equal(info.variant,row.variant)
        assert.equal(info.station,row.lab==='轨道');assert.equal(info.geometry,21);assert.equal(info.lead,32);assert.equal(info.clipped,0)
        assert(info.w>0&&info.h>0&&info.phase.length&&info.status.length)
        assert.equal(+info.n,['C','TE'].includes(info.variant)?128:0)
        const file=id+'-'+v+'.png'
        await p.screenshot({path:path.join(output,file),fullPage:true,timeout:130000})
        records.push({...info,file});console.log(id,v,info.status,info.phase)
      }
      await shot('wrist')
      for(const v of (row.lab==='轨道'?['wide','station','line','hand','root','cut']:['wide','line','hand','root','join'])){
        await p.locator('[data-v="'+v+'"]').click();await shot(v)
      }
      await p.locator('#heavy').click();await shot('peak')
      await p.locator('#terminal').click();await shot('end')
    }
    assert.deepEqual(errors,[]);assert.deepEqual(external,[])
  }finally{
    fs.writeFileSync(path.join(output,'检查.json'),JSON.stringify({records,errors,external},null,2))
    await b.close()
  }
})().catch(x=>{console.error(x);process.exitCode=1})
