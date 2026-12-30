const {chromium}=require('playwright'),{pathToFileURL}=require('url'),path=require('path'),fs=require('fs'),assert=require('assert')
const root=path.resolve(__dirname,'../..'),dir=path.join(root,'构建/界面')
const url=pathToFileURL(process.argv[2]||path.join(root,'接触与装配核验.html')).href
fs.mkdirSync(dir,{recursive:true})
;(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.J599_CHROME||'/usr/bin/google-chrome',args:['--no-sandbox','--disable-dev-shm-usage','--disable-background-networking']})
 const errors=[],log=[],requests=[]
 try{
  for(const width of [1360,830,640,391,320]){
   const p=await browser.newPage({viewport:{width,height:width<690?864:1040},deviceScaleFactor:width>830?.88:1,colorScheme:width===640?'dark':'light'})
   p.on('pageerror',e=>errors.push(String(e)));p.on('request',r=>{if(/^https?:/.test(r.url()))requests.push(r.url())})
   await p.route('http*://**/*',r=>r.abort());await p.goto(url)
   await p.evaluate(()=>document.fonts.ready)
   const snap=async(name)=>{
    const line=await p.evaluate(()=>({
      width:innerWidth,scroll:document.documentElement.scrollWidth,overflow:[...document.querySelectorAll('section,td,th,p,button,select,nav')].filter(x=>x.clientWidth&&x.scrollWidth>x.clientWidth+2).map(x=>[x.tagName,x.id,x.clientWidth,x.scrollWidth]),
      choice:document.querySelector('#model [aria-pressed=true]').dataset.key,near:[...document.querySelectorAll('.summary strong')].map(x=>x.textContent),
      readings:document.getElementById('read').innerText,rows:document.querySelectorAll('#grid tbody tr').length,
      drawn:document.getElementById('curve').getContext('2d').getImageData(0,0,document.getElementById('curve').width,document.getElementById('curve').height).data.filter((x,i)=>i%4===3&&x!==0).length
    }))
    log.push(line)
    if(name)await p.screenshot({path:path.join(dir,'核验-'+name+'.png'),fullPage:true})
    if(line.scroll!==line.width||line.overflow.length>0)console.log(line)
    assert.equal(line.scroll,line.width);assert.equal(line.overflow.length,0);assert(line.drawn>1000)
    assert(!line.readings.includes('undefined')&&!line.readings.includes('NaN'))
    if(!process.argv[2])assert.equal(line.rows,8)
    return line
   }
   const init=await snap(width)
   assert.deepStrictEqual(init.near,['0 次停顿','8 次停顿'])
   await p.locator('#next').click();assert.notEqual((await snap()).readings,init.readings)
   for(const opt of ['d1362','low','high','light','base']){
      await p.locator('#condition').selectOption(opt)
      const d=await snap(width===1360 && opt==='high'?'高速':'')
      assert.equal(d.near[1],opt==='high'?'0 次停顿':'8 次停顿')
      assert.equal(await p.locator('#next').isDisabled(),opt==='high')
   }
   await p.locator('[data-key="C"]').click();await p.locator('#metric').selectOption('1')
   const second=await snap(width===1360?'满针':'');assert.equal(second.choice,'C')
   await p.locator('#replay').click();await p.waitForTimeout(240);await p.locator('#replay').click()
   assert.notEqual((await snap()).readings,second.readings)
   await p.locator('[data-key="TE"]').click()
   for(const value of ['2','3','0']){await p.locator('#metric').selectOption(value);assert.equal((await snap()).choice,'TE')}
   if(init.rows){
    const buttons=p.locator('#grid tbody button')
    for(let i=0;i<8;i++){
      const item=buttons.nth(i)
      await item.click()
      assert.equal(await p.locator('#detail h3').textContent(),await item.textContent())
      assert(!(await p.locator('#detail').textContent()).match(/NaN|undefined/))
    }
    await buttons.nth(2).click();assert((await p.locator('#detail').textContent()).includes('寻键中止'))
    await buttons.nth(3).click();const before=await p.locator('#detail').innerText()
    await p.locator('#force').selectOption({index:1});assert.notEqual(await p.locator('#detail').innerText(),before)
    await snap(width===391?'查数':'')
   }
   await p.close()
  }
  if(!process.argv[2])fs.writeFileSync(path.join(root,'验证/核验页.json'),JSON.stringify({tests:log,errors,requests},null,2))
 }finally{await browser.close()}
 console.log(log.length,'screens tested');assert.deepStrictEqual(errors,[]);assert.deepStrictEqual(requests,[])
})().catch(e=>{console.error(e);process.exitCode=1})
