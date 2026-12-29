const {chromium}=require('playwright'),path=require('path'),{pathToFileURL}=require('url'),fs=require('fs'),assert=require('assert')
const root=path.resolve(__dirname,'../..'),desk=path.join(root,'构建','界面')
fs.mkdirSync(desk,{recursive:true})
;(async()=>{
 const b=await chromium.launch({executablePath:process.env.J599_CHROME||'/usr/bin/google-chrome',args:['--no-sandbox','--disable-dev-shm-usage','--disable-background-networking','--enable-unsafe-swiftshader','--use-angle=swiftshader','--disable-gpu-watchdog'],headless:true})
 try{
  let p=await b.newPage({viewport:{width:1380,height:932},deviceScaleFactor:.87})
  const errors=[],network=[],screens=[]
  p.setDefaultTimeout(100000)
  p.on('pageerror',e=>{console.log(e);errors.push(String(e))})
  p.on('console',m=>{if(m.type()==='error'){console.log(m.text());errors.push(m.text())}})
  p.on('request',r=>{if(r.url().startsWith('http'))network.push(r.url())})
  await p.route('http*://**/*',r=>r.abort())
  await p.goto(pathToFileURL(path.join(root,'三指地面回放.html')).href)
  await p.waitForFunction(()=>document.getElementById('loading').hidden)
  const snap=async(label,doImage=true)=>{
   await p.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))))
   const t=await p.evaluate(()=>{
    const s=id=>document.getElementById(id).textContent
    return {id:document.getElementById('case').selectedIndex,t:s('time'),display:s('badge'),name:s('name'),stage:s('outcome'),D:s('depth'),N:[s('force0'),s('force1'),s('force2')],seat:s('seat'),arrow:s('pairs'),width:innerWidth,over:document.body.scrollWidth-innerWidth,ok:document.getElementById('loading').hidden}
   })
   assert(t.ok&&t.over===0);assert(t.N.every(n=>isFinite(Number(n))))
   if(doImage)await p.screenshot({path:path.join(desk,'实程-'+label+'.png'),fullPage:true,timeout:100000})
   console.log(label,t.id,t.t,t.D,t.N.join(','))
   screens.push(t);return t
  }
  const cl=k=>p.locator(k).click()
  const ev=async k=>p.locator('#case').selectOption({index:k})
  const initial=await snap('初始');assert(initial.id===0)
  await cl('[data-pt="pickup"]');await snap('全景')
  await cl('[data-pt="grip"]');await snap('取件')
  await cl('[data-pt="seek"]');await snap('寻键')
  await cl('[data-pt="stage"]');await snap('交接')
  await cl('[data-pt="rotate"]');await snap('旋进')
  await cl('#peak');let v=await snap('满针峰');assert.deepStrictEqual(v.N,['22.47','31.79','51.14'])
  await cl('#hand');await snap('连接器')
  await cl('#hand')
  for(let k of [1,2,3,4,5,0]){
     await ev(k);await cl('[data-pt="hold"]')
     let r=await snap('末态'+k,[0,1,4].includes(k))
     assert.equal(r.id,k);assert.equal(r.stage,k===4?'机械保持通过':'未抵实')
     assert(r.N.every(x=>+x===0));assert.equal(r.arrow,k<=1?'128 / 128':'无针')
     assert(k===4 ? +r.seat.split(' ')[0]>27.5 : r.seat==='0.00 N')
  }
  await ev(1);await cl('#peak');v=await snap('TE峰');assert.deepStrictEqual(v.N,['29.87','64.25','24.25'])
  await p.locator('#span').selectOption('4')
  await p.locator('#plot').click({position:{x:258,y:76}})
  await cl('#play');await p.waitForTimeout(850);await cl('#play');await snap('定位',false)
  await p.setViewportSize({width:390,height:862});await snap('移动端')
  await p.setViewportSize({width:320,height:732});await snap('窄屏')
  assert.deepStrictEqual(errors,[]);assert.deepStrictEqual(network,[])
  fs.writeFileSync(path.join(root,'验证/回放.json'),JSON.stringify({screens,errors,network},null,2))
 }finally{await b.close()}
})()
