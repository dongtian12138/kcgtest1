const fs=require('fs'),path=require('path'),assert=require('node:assert/strict'),{pathToFileURL}=require('url'),{chromium}=require('playwright')
const folder=path.resolve(__dirname,'../../..')
const dest=path.resolve(process.argv[2]),pub=process.argv.includes('--install')
fs.mkdirSync(dest,{recursive:true})
const source=path.join(folder,'接触与装配核验.html'),pdf=path.join(dest,'双模型核验.pdf')
;(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--no-sandbox','--disable-dev-shm-usage','--disable-background-networking','--disable-gpu']})
 const stat={},errors=[]
 try{
  const p=await browser.newPage({viewport:{width:1200,height:1260},offline:true,deviceScaleFactor:1})
  p.on('pageerror',err=>errors.push(String(err)))
  p.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url())})
  p.setDefaultTimeout(90000)
  await p.goto(pathToFileURL(source).href,{waitUntil:'load'})
  await p.evaluate(async()=>{await document.fonts.ready;await Promise.all([...document.images].map(f=>f.decode()))})
  const width=async()=>p.evaluate(()=>({horizontal:document.documentElement.scrollWidth-innerWidth,invalid:/undefined|NaN|Infinity|None/.test(document.body.innerText)}))
  stat.screen=await width();assert.deepEqual(stat.screen,{horizontal:0,invalid:false})
  await p.setViewportSize({width:390,height:860})
  stat.phone=await width();assert.deepEqual(stat.phone,stat.screen)
  await p.setViewportSize({width:1200,height:1260});await p.emulateMedia({media:'print'})
  // Omit workspace-specific paths in PDF annotations.
  await p.evaluate(()=>{for(const el of document.links)if(!el.href.startsWith('https://'))el.setAttribute('href','#page1');document.querySelector('nav').remove();for(const el of document.querySelectorAll('a[href="#page1"]'))el.removeAttribute('href')})
  stat.pages=await p.evaluate(()=>[...document.querySelectorAll('.sheet')].map((el,i)=>{
   const body=el.querySelector('.content'),rect=body.getBoundingClientRect(),foot=el.querySelector('footer').getBoundingClientRect()
   return {n:i+1,gap:Math.round(foot.top-rect.bottom),overflow:body.scrollWidth-body.clientWidth,heading:body.querySelector('h1,h2').textContent}
  }))
  console.log(stat.pages.map(r=>[r.n,r.gap,r.overflow]))
  await p.pdf({path:pdf,format:'A4',printBackground:true,preferCSSPageSize:true,tagged:true,displayHeaderFooter:false,outline:true})
  assert.equal(stat.pages.length,14);assert.equal(errors.length,0)
  fs.writeFileSync(path.join(dest,'印刷.json'),JSON.stringify(stat,null,2))
  if(pub){
   assert(stat.pages.every(a=>a.gap>=8&&a.overflow===0),'wrong page extent')
   fs.copyFileSync(pdf,path.join(folder,'双模型核验.pdf'))
  }
  await p.emulateMedia({media:'screen'})
  for(const [index,place]of [folder,path.resolve(folder,'../交付件')].entries()){
   let file=path.join(place,'打开模型.html');if(!fs.existsSync(file))continue
   await p.goto(pathToFileURL(file).href,{waitUntil:'load'})
   const refs=await p.evaluate(()=>[...document.querySelectorAll('a[href],img[src]')].map(n=>n.getAttribute('href')||n.getAttribute('src')))
   for(const f of refs)if(!/^(?:https|#)/.test(f))assert(fs.existsSync(path.join(place,f)),f)
   for(const x of [1372,390]){
     await p.setViewportSize({width:x,height:960})
     const status=await width()
     assert.equal(status.invalid,false)
     console.log(index,x,refs.length,status.horizontal)
     if(index)await p.screenshot({fullPage:true,path:path.join(dest,'模型入口-'+x+'.png')})
     assert.equal(status.horizontal,0)
   }
  }
  assert.equal(errors.length,0)
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
