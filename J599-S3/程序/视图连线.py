"""Share the R2 geometry renderer, but replace coordinates, cam, trace and caption together."""
from 派生 import old,new,base,read,cp,sha
from pathlib import Path
import os,json,shutil
import numpy as np
ref=old/'程序/view';dst=new/'程序/view'
def adapt(name,pairs):
    s=(ref/name).read_text()
    for oldtext,newtext in pairs:
        if oldtext not in s:raise ValueError((name,oldtext))
        s=s.replace(oldtext,newtext)
    (dst/name).write_text(s)
def main():
    folder=new/'验证/力学';source=base/'验证/旋松/resolution'
    (folder/'方向性').mkdir(exist_ok=True,parents=True)
    tmp=new/'构建/FEM'
    if not tmp.exists():tmp.symlink_to(old/'构建/FEM',target_is_directory=True)
    assert tmp.resolve()==(old/'构建/FEM').resolve()
    # Only use shared seal deformation fields for unchanged parts.
    for a in ['lip_empty10_n400','lip_socket10_n400','lip_populated10_n400','ring_log4']:
        assert (tmp/a/'field.npz').is_file()
    events=[]
    for c,key in zip('ABC',['空孔','装孔','满针']):
        p=source/f'{c}_S3_512000.csv';q=read(p.with_suffix('.json'))
        assert q['recorder_sha256']==sha(p) and q['cycle_ok'] and q['version']=='J599-S3.0'
        cp(p,folder/'整圈'/(key+'.csv'))
        r=np.genfromtxt(p,names=True,delimiter=',')
        events.append([dict(s=v['start_s'],t=v['end_s'],a=v['deg']) for v in q['loosen']['events'] if v['kind']=='行程中'])
        T=q['reverse_start_s']-.77
        for sign,start,lab in ((1,.19,'fwd'),(-1,q['reverse_start_s'],'rev')):
            ix=(r['t']>start)&(r['t']<=start+2*np.pi/q['rate_rad_s'])
            x=np.c_[r['t'][ix]-start,r['drive'][ix]*sign]
            np.savetxt(folder/'方向性'/f'{c}_{lab}.csv',x,fmt='%.10g',delimiter=',',comments='',header='time_s,effort_Nmm')
    assert abs(T-4.484)<1.e-8
    adapt('交换模型.py',[('J599 R2.3 assembly','J599 S3.0 assembly, equivalent three-cycle anti-decoupling surface')])
    adapt('检具数据.py',[("a=a[(a['time_s']>.17)&(a['time_s']<.62)]","a=a[a['time_s']>0]"),
                     ('return dict(cycles=rows,matched=traces,pins=pins)','return dict(cycles=rows,matched=traces,pins=pins,stops='+repr(events)+')')])
    adapt('曲线.js',[('side?Math.min(-.08,lo-.02)','side?Math.min(-.08,lo-.02)'),
        ('side?(b>.5?[0,.2,.4,.6]:[0,.15,.30])','side?([0,.4,.8,1.2,1.6,2].filter(t=>t<b))')])
    adapt('模型页.html',[('R2.3','S3.0'),('M12 55L206 10L258 55','M12 55L255.72 10L258 55'),
      ('5.29°','120°'),('x="212" y="10"','x="215" y="13"'),
      ('防松件为参考构型，齿数及力矩未经样件标定','每圈三次按样件反馈拟合。内部结构、起始角与力矩待实测'),
      ('J599_双向启停.html','J599_三次卡顿.html'),('正反转慢放与启停记录','旋松全程与对照试验'),
      ('<div id="faceSwitch"','''<div id="stops" class="trio" hidden role="group" aria-label="定位旋松停顿"><button>第 1 次</button><button>第 2 次</button><button>第 3 次</button></div>
<div id="faceSwitch"''')])
    adapt('检视.js',[('R2.3','S3.0'),('动棘轮','等效动轮'),('静棘轮','等效静轮'),('端齿怎样防松','一圈三次的等效面'),
        ('图示 68 齿取自同系列光纤型的公开图例。样件的齿数、齿形和弹簧预压待实测。','120° 来自旋松约一圈有三次卡顿。实物齿数未知。曲线为同速驱动的整圈阻力矩，含起动。'),
        ('参考齿距','等效周期'),('参考齿高','假设升程'),('端齿相位','周期相位'),('同速正反转阻力矩','同速整圈驱动阻力矩'),
        ('t<3.34','t<4.824'),('t<3.63','t<5.114'),('t<3.77','t<5.254'),("['photo',3.50]","['photo',4.984]"),('3.5/meta.rig','4.984/meta.rig'),
        ("   readout(t.toFixed(3),'s')","""   const events=meta.rig.stops[metal]
   const stopped=events.findIndex(e=>t>=e.s&&t<e.t)
   for(const [i,b]of [...el('stops').children].entries()){
     b.classList.toggle('on',i==stopped);b.setAttribute('aria-pressed',String(i==stopped))
     b.hidden=!events[i]
   }
   if(stopped>=0)el('stageName').textContent='旋松 · 第 '+(stopped+1)+' 次停顿　'+events[stopped].a.toFixed(1)+'°'
   readout(t.toFixed(3),'s')"""),
        (" el('curveBox').hidden=mode!='lock'&&mode!='rig'"," el('stops').hidden=mode!='rig'\n el('curveBox').hidden=mode!='lock'&&mode!='rig'"),
        ('function changeBy(x){',"""for(const [i,b]of [...el('stops').children].entries())b.addEventListener('click',()=>{
 state.active=0
 const e=meta.rig.stops[state.metal][i]
 changeBy(.5*(e.s+e.t)/meta.rig.cycles[state.metal].duration)
 renderPose()
})
function changeBy(x){""")])
    adapt('离线检查.cjs', [("   await click('#seat');q=await snapshot('11-clear'", """   for(const state of ['kitA','kitB','kitC']){
     await click('#'+state)
     for(let j=0;j<3;j++){
       await p.locator('#stops button').nth(j).click()
       assert((await p.locator('#stageName').textContent()).includes('第 '+(j+1)+' 次停顿'))
     }
   }
   await click('#seat');q=await snapshot('11-clear'""")])
if __name__=='__main__':main()
