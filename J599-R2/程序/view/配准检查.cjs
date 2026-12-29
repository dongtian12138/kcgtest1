const {chromium}=require('playwright'),fs=require('fs'),path=require('path'),{pathToFileURL}=require('url')
const root=path.resolve(__dirname,'../..'),dir=path.join(root,'构建','比对'),viz=path.join(root,'程序/view')
const js=require('esbuild').buildSync({bundle:true,minify:true,write:false,stdin:{contents:fs.readFileSync(path.join(viz,'检视.js'),'utf8')+'\n'+fs.readFileSync(path.join(viz,'同角度.js'),'utf8'),resolveDir:viz},nodePaths:process.env.NODE_PATH.split(path.delimiter)})
const tpl=fs.readFileSync(path.join(viz,'模型页.html'),'utf8'),atlas=path.join(root,'构建/mesh/')
fs.writeFileSync(path.join(dir,'project.html'),tpl.replace('@@JS@@',()=>js.outputFiles[0].text.replaceAll('</script','<\\/script')).replace('@@META@@',()=>JSON.stringify({...JSON.parse(fs.readFileSync(atlas+'atlas.json','utf8')),stopAngle:161.8076951546,backlash:.1906410588864,illustrativeTransfer:8.24})).replace('@@MESH@@',()=>fs.readFileSync(atlas+'atlas.bin.gz').toString('base64')))
const poses=JSON.parse(fs.readFileSync(path.join(dir,'姿态.json'),'utf8'))
;(async()=>{
 const browser=await chromium.launch({executablePath:process.env.J599_CHROME||'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--enable-unsafe-swiftshader','--use-angle=swiftshader','--disable-background-networking']})
 try{
   const page=await browser.newPage({viewport:{width:1100,height:720}})
   page.on('pageerror',e=>console.log('Error',e.message))
   await page.goto(pathToFileURL(path.join(dir,'project.html')).href)
   await page.waitForSelector('html[data-ready="1"]',{timeout:65000})
   for(let p of poses){
    if(process.argv.length>2&&!process.argv.slice(2).includes(String(p.number)))continue
    const b=await page.evaluate(({p,l})=>window.captureReference(p,l),{p,l:Number(process.env.LONG_EDGE)||2320})
    fs.writeFileSync(path.join(dir,'model'+p.number+'.png'),Buffer.from(b,'base64'))
    console.log(p.number,b.length)
   }
 }finally{await browser.close()}
})()
