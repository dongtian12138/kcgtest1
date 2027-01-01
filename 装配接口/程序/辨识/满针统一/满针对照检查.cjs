const assert=require('node:assert/strict'),{chromium}=require('playwright'),{pathToFileURL,fileURLToPath}=require('node:url'),fs=require('node:fs'),path=require('node:path')
const [base,folder,decl]=process.argv.slice(2),file=pathToFileURL(path.join(base,'满针对照.html')).href
const data=JSON.parse(fs.readFileSync(decl,'utf8'))
;(async()=>{
 const br=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-gpu','--disable-background-networking','--disable-dev-shm-usage']})
 let checked=0;const err=[];fs.mkdirSync(folder,{recursive:true})
 try{
  const p=await br.newPage({offline:true,viewport:{width:1280,height:880}})
  p.on('request',q=>{if(q.url()!==file)err.push(q.url())});p.on('pageerror',e=>err.push(String(e)))
  await p.goto(file)
  assert.deepEqual(err,[])
  assert.equal(await p.locator('#grid tbody tr').count(),data.profiles.length)
  const seen=new Set()
  for(const noise of [0,1]){
   await p.locator('#sensor [data-noise="'+noise+'"]').click()
   for(const suite of [0,1]){
    await p.locator('#suite [data-scope="'+suite+'"]').click()
    const avail=data.records.filter(q=>Number(q.i%2===0)===noise&&Number(q.group>=5)===suite&&q.state!=='none')
    assert.equal(await p.locator('button.cell:enabled').count(),avail.length)
    for(const r of avail){
     await p.locator('button[data-v="'+r.v+'"][data-t="'+r.id+'"]').click()
     const b=await p.evaluate(()=>({header:document.querySelector('#cardhead').innerText,links:Array.from(document.querySelectorAll('a[href]'),e=>e.href),rows:document.querySelectorAll('#bars tbody tr').length,
      stat:Array.from(document.querySelectorAll('#stats b'),x=>parseInt(x.textContent)),status:document.querySelector('#cardhead .badge').classList[1],text:document.querySelector('#card').textContent}))
     assert.ok(b.header.includes(r.v)&&b.header.includes(r.id));assert.equal(b.rows,r.peak?3:0)
     assert.equal(b.status,r.state)
     const selected=avail.filter(x=>x.v===r.v),pass=selected.filter(x=>x.state==='pass')
     assert.deepEqual(b.stat,[pass.filter(x=>x.environment==='ground').length,pass.filter(x=>x.environment==='orbit').length,pass.filter(x=>x.environment==='ground'&&pass.some(q=>q.environment==='orbit'&&q.group===x.group)).length,selected.length])
     if(r.peak)for(const f of r.peak)assert.ok(b.text.includes(f.toFixed(2)))
     if(r.normal){
      const vals=await p.locator('#normal tbody tr').allTextContents()
      assert.equal(vals.length,3)
      for(let n=0;n<3;n++){assert.ok(vals[n].includes(r.normal[n].toFixed(2)));assert.ok(vals[n].includes(r.point[n].toFixed(2)))}
     }
     for(const url of b.links){const f=fileURLToPath(url);assert.ok(f.startsWith(base+path.sep)&&fs.existsSync(f),f)}
     if(!seen.has(r.state)){await p.screenshot({path:path.join(folder,r.state+'.png'),fullPage:true});seen.add(r.state)}
     checked++
    }
   }
  }
  await p.setViewportSize({width:396,height:840})
  for(const b of ['noise','scope'])await p.locator('[data-'+b+'="0"]').click()
  assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth))
  await p.screenshot({path:path.join(folder,'mobile.png'),fullPage:true})
  assert.deepEqual(err,[])
  console.log('verified launches',checked,'states',Array.from(seen).join(','),'offline')
 }finally{await br.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
