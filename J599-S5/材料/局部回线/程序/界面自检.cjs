const path=require('path'),fs=require('fs'),assert=require('assert/strict'),{chromium}=require('playwright'),{pathToFileURL}=require('url');
(async()=>{
const root=path.resolve(process.argv[2]||path.join(__dirname,'..')),out=path.join(root,'计算','界面测试');fs.mkdirSync(out,{recursive:true});
const browser=await chromium.launch({executablePath:process.env.CHROME_BIN||'/usr/bin/google-chrome',headless:true,args:['--disable-background-networking','--disable-dev-shm-usage','--disable-gpu']});
let results=[];
try{
for(let [width,height]of [[1360,940],[390,844]]){
 const page=await browser.newPage({viewport:{width,height},acceptDownloads:true});let errs=[];
 page.on('pageerror',e=>errs.push(String(e)));page.on('console',msg=>{if(msg.type()==='error')errs.push(msg.text())});
 await page.goto(pathToFileURL(path.join(root,'局部换向检具.html')).href);
 await page.waitForFunction(()=>document.querySelector('#chart').childNodes.length>8,null,{timeout:3000});
 const info=async()=>page.evaluate(()=>Object.fromEntries(['kind','read','push','pull','work','insight','snapshot','total'].map(k=>[k,document.getElementById(k).textContent])));
 const start=await info();
 assert(start.pull.includes('70.41'));
 await page.screenshot({path:path.join(out,'A_'+width+'.png'),fullPage:true});
 if(await page.locator('#roundBtn').isVisible()){
   await page.locator('#roundBtn').click();
   assert((await info()).pull.includes('12.48'));
   assert((await info()).total.includes('12.48'));
   assert((await info()).insight.includes('56.11'));
   assert(await page.locator('#rounded').isVisible());
   await page.screenshot({path:path.join(out,'A_rounded_'+width+'.png'),fullPage:true});
   await page.locator('#stepBtn').click();
 }
 await page.getByRole('button',{name:'14.88',exact:true}).click();
 const hold=await info();assert(hold.kind.includes('留出'));
 await page.screenshot({path:path.join(out,'A_hold_'+width+'.png'),fullPage:true});
 await page.locator('#chart').hover();assert(await page.locator('#tip').isVisible());
 await page.getByRole('button',{name:'B　插座装孔'}).click();
 await page.getByRole('button',{name:'抵肩'}).click();
 const socket=await info();assert(socket.pull.includes('7.29'));
 await page.screenshot({path:path.join(out,'B_'+width+'.png'),fullPage:true});
 const [download]=await Promise.all([page.waitForEvent('download'),page.locator('#download').click()]);
 await download.saveAs(path.join(out,'B_'+width+'.csv'));
 const count=fs.readFileSync(path.join(out,'B_'+width+'.csv'),'utf8').trim().split('\n').length;assert.equal(count,402);
 const diff=await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth);assert(diff<=1,'content overflows');
 assert.deepEqual(errs,[]);
 results.push({width,start,hold,socket,count,overflow:diff,errs});await page.close()
}
}finally{await browser.close()}
fs.writeFileSync(path.join(out,'test.json'),JSON.stringify(results,null,2));
console.log(results.map(x=>[x.width,x.start.pull,x.hold.kind,x.socket.pull,x.overflow]));
})().catch(e=>{console.error(e);process.exitCode=1})
