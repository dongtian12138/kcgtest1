const {chromium}=require('playwright'),{pathToFileURL}=require('url'),path=require('path'),fs=require('fs')
const h=path.resolve(__dirname,'../..'),dest=process.argv[2]||path.join(h,'J599_模型说明与验证.pdf')
;(async()=>{
 const browser=await chromium.launch({executablePath:process.env.J599_CHROME||'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-background-networking','--disable-dev-shm-usage']})
 try{
  const p=await browser.newPage({viewport:{width:1000,height:1200}})
  await p.emulateMedia({media:'print'})
  await p.goto(pathToFileURL(path.join(h,'构建/图表/说明书.html')).href)
  const gaps=await p.evaluate(async()=>{await document.fonts.ready
   await Promise.all([...document.images].map(img=>img.decode()))
   return [...document.querySelectorAll('article')].map(el=>{
     const footer=el.querySelector('footer'),last=footer.previousElementSibling
     return [el.className,Math.round(el.getBoundingClientRect().bottom-footer.getBoundingClientRect().bottom),Math.round(footer.getBoundingClientRect().top-last.getBoundingClientRect().bottom)]
   })
  })
  console.log('page, footer margin and clearance',JSON.stringify(gaps))
  await p.pdf({path:dest,format:'A4',preferCSSPageSize:true,displayHeaderFooter:false,printBackground:true,tagged:true})
  if(gaps.some(([p,m,g])=>m<28||g<0))throw Error('overflow')
 }finally{await browser.close()}
})()
