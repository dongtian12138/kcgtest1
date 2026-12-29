// Exercise the local deliverable, including file:// startup without network access.
const {chromium}=require('playwright'),fs=require('fs'),path=require('path'),{pathToFileURL}=require('url'),assert=require('assert')
const root=path.resolve(__dirname,'../..'),file=path.join(root,'视图','J599_结构与装配.html')
const destination=path.join(root,'构建','界面检查')
fs.mkdirSync(destination,{recursive:true})
// Independent numerical output at the selected insertion station.
const dataPIN=fs.readFileSync(path.join(root,'模型/力学/pin.csv'),'utf8').trim().split('\n').slice(1).map(u=>u.split(',').map(Number))
const lead=dataPIN.find(v=>Math.abs(v[0]-11.89)<1e-7)
const pushed=(lead[2]+lead[5]).toFixed(3),pulling=(lead[2]-lead[6]).toFixed(3),straight=dataPIN.at(-1)[5].toFixed(3)
assert(lead[1]>0&&pushed!==pulling&&+straight>0)
;(async()=>{
 const b=await chromium.launch({executablePath:process.env.J599_CHROME||'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--enable-unsafe-swiftshader','--use-angle=swiftshader','--disable-background-networking']})
 try{
   const p=await b.newPage({viewport:{width:1360,height:836},colorScheme:'light'})
   const errors=[],net=[],checks=[]
   p.setDefaultTimeout(90000)
   p.on('pageerror',e=>errors.push(e.message))
   p.on('request',r=>{if(r.url().startsWith('http'))net.push(r.url())})
   await p.route('http*://**/*',route=>route.abort())
   await p.goto(pathToFileURL(file).href)
   await p.waitForSelector('html[data-ready="1"]')
   const click=arg=>p.locator(arg.startsWith('#')?arg:'button[data-mode="'+arg+'"]').click()
   const snapshot=async(name,expected)=>{
     await p.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))))
     const state=await p.evaluate(()=>{
         const pick=s=>document.querySelector(s)
         const stage=pick('#stage'),w=pick('#screen'),n=pick('nav')
         return {active:pick('nav [aria-pressed=true]').getAttribute('data-mode'),label:pick('#stageName').textContent,
           value:pick('#value').textContent,kit:pick('#kit [aria-pressed=true]').dataset.build,metrics:pick('#metrics').innerText,exitBranch:pick('#outBranch').classList.contains('on'),view:[innerWidth,innerHeight],
           overflowX:Math.max(0,document.body.scrollWidth-innerWidth),navWrap:n.scrollHeight-n.clientHeight,
           loading:!pick('#loading').hidden,canvas:[w.width,w.height],lost:w.getContext('webgl2').isContextLost(),
           stageVisible:stage.clientWidth>20&&stage.clientHeight>20}
     })
     checks.push({name,...state});console.log(name,state.active,state.label,state.value,state.overflowX,state.navWrap,state.lost)
     assert.equal(state.active,expected);assert.equal(state.loading||state.lost||!state.stageVisible,false)
     assert.equal(state.overflowX,0);assert(state.navWrap<6,'navigation wrap')
     await p.screenshot({path:path.join(destination,name+'.png'),fullPage:true,timeout:90000})
     return state
   }
   await snapshot('01-side','pair')
   await click('#open');let q=await snapshot('02-open','pair');assert(q.value.includes('18.00'))
   await click('#photo');await click('cut');await snapshot('03-cut','cut')
   await click('cell');await click('#seat');q=await snapshot('04-cell-a','cell');assert(q.kit==='A'&&q.label.includes('空孔'))
   await click('#kitB');q=await snapshot('05-cell-b','cell');assert(q.kit==='B'&&q.label.includes('装孔'))
   await click('#kitC');q=await snapshot('05a-cell-c','cell');assert(q.kit==='C'&&q.label.includes('满针')&&q.metrics.includes(straight))
   await click('#photo');q=await snapshot('05b-leaf-c','cell');assert(q.metrics.includes(pushed))
   await click('#outBranch');q=await snapshot('05c-unload','cell');assert(q.exitBranch&& q.metrics.includes(pulling)&&!q.metrics.includes(pushed))
   await click('#loadBranch');await click('#seat');await click('cut');await snapshot('05d-full-cut','cut')
   await click('rear');await click('#frontPanel');await snapshot('06-front','rear')
   await click('#backPanel');await click('#kitA');await snapshot('07-rear','rear')
   await click('lock');await snapshot('08-lock','lock')
   await click('#wind')
   await p.waitForFunction(()=>document.getElementById('motion').valueAsNumber>3500)
   if(await p.locator('#wind').textContent()==='暂停')await click('#wind')
   await click('parts');await snapshot('09-explode','parts')
   await click('rig');await click('#kitC');await click('#photo')
   q=await snapshot('09b-C-release','rig');assert(q.metrics.includes('128 对针孔'))
   await click('#kitA');await click('#photo');q=await snapshot('10-release','rig');assert(q.label.includes('卸载'))
   await click('#seat');q=await snapshot('11-clear','rig');assert(q.label.includes('退出'))
   await click('#open');await click('#kitB');q=await snapshot('12-time-zero','rig');assert(q.value.startsWith('0.000'))
   await p.setViewportSize({width:390,height:844});await p.emulateMedia({colorScheme:'dark'})
   await click('pair');await click('#photo');await snapshot('13-mobile','pair')
   await click('cell');await click('#kitC');await click('#photo');await snapshot('14-mobile-cell','cell')
   await p.setViewportSize({width:320,height:742});await click('lock');await snapshot('15-narrow','lock')
   assert.deepStrictEqual(errors,[]);assert.deepStrictEqual(net,[])
   const report={browser:b.version(),network_requests:net,page_errors:errors,checks}
   fs.writeFileSync(path.join(root,'验证/几何/浏览器检视.json'),JSON.stringify(report,null,2))
 }finally{await b.close()}
})()
