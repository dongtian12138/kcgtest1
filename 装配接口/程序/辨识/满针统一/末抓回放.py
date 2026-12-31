"""Standalone S4-C last-grip diagnostic. No tray prefix is shown.
All displayed poses, pressure and cable samples belong to one branch."""
from 画面 import *
import numpy as np
from 进度 import raw,lines
from 指令 import once
def create():
    v='P02';t='C_L01';parent='land_sweep';branch='efficiency'
    base=D/v/'同抓'/parent/branch/'C_L01_238_243/记录'
    proof=O/v/'末抓复证.json'
    record=read(proof);assert record['short_only']and not record['scored']
    report=read(O/v/'同抓'/parent/branch/'C_L01_238_243.json')
    assert report['receipt']==sha(base/'receipt.json') and report['held3']
    root=D/v/'末抓镜头';ready=root/t;e=O/v/'末抓镜头'
    ready.mkdir(exist_ok=True,parents=True)
    p,g,o=paths(v,t)
    for f in ['pickup/parameters.json','pickup/prefix.json','harness.json']:
        dest=ready/f;dest.parent.mkdir(exist_ok=True)
        if not dest.exists():shutil.copy2(p/f,dest)
        assert sha(dest)==read(p/'manifest.json')[f]
    # Use L's exact contact and bridge conversion, with a new time origin
    # and the recorded post-step trajectory in this particular segment.
    n=record['uninterrupted']
    h=raw(base/'loom.f64',240);poses=raw(base/'trace.csv.poses',31)
    assert len(poses)==n and (base/'digits.f32.fixture').stat().st_size==0
    origin=poses[0,0]-1./7680
    key=np.rint((h[:,0]-origin)*7680).astype(int)
    assert min(key)>0 and max(key)<n and np.all(np.diff(key)==32)
    assert abs(poses[key-1,0]-h[:,0]).max()<1.e-6
    # At each use retain the unrounded full-rate event index.
    ids=np.unique(np.r_[np.arange(0,len(h),10),len(h)-1]);base_time=float(h[0,0])
    clock=key[ids];ticks=h[ids,0]-base_time
    q=poses[clock-1]
    assert np.max(abs(q[:,0]-h[ids,0]))<1.e-6
    from scipy.spatial.transform import Rotation
    R=Rotation.from_quat(q[:,[26,27,28,25]]).as_matrix()
    error=np.max(np.linalg.norm(q[:,22:25]+31.*R[:,:,2]-h[ids,228:231],axis=1))
    assert error<1.e-6
    events=[];count=0
    labels={6:'正旋',0:'换抓及停顿',5:'同抓检验',2:'开指',3:'抬手',8:'手腕回中'}
    for a in lines(base/'trace.csv.forces'):
        ix=int(a['index']);kind=int(a['act'])
        if ix<0:continue
        duration=int(a['steps'])
        title='离手保持' if ix==488 else '撤手' if ix==487 else labels[kind]
        events.append((title,count,count+duration,None,ix,None))
        count+=duration
    assert count==n
    raw_source=(L/'工具/记录.py').read_text()
    def between(a,b):return raw_source[raw_source.index(a):raw_source.index(b,raw_source.index(a))]
    fields=between(" kit=rows(d/'digits.f32.hand'",' h=rows(d/').strip().splitlines()
    code='def assemble():\n'+'\n'.join(' '+k.strip()for k in fields)+'\n'
    code+=' poses=q;pos=True;early=0;tstart=clock[0];cable=h[ids,32:131].reshape(len(ids),33,3)\n'
    code+=between(" snapshot=poses", " desc=[]")
    code=code.replace("late/'m2_steps.f64'","d/'thread.f64'").replace("late/'trajectory.csv.","d/'trace.csv.")
    code=code.replace('p/\'姿态.npz\'','destination/\'姿态.npz\'')
    info=dict(np=np,rows=lambda f,w,dtype='<f8':raw(f,w,np.dtype(dtype).itemsize),d=base,h=h,ids=ids,
              ticks=ticks,clock=clock,n=n,events=events,q=q,destination=ready,comp=raw(base/'digits.f32.split',24,4).reshape(-1,3,8))
    exec(compile(code,'<24Hz single grasp>','exec'),info);info['assemble']()
    sec=lambda step:float(max(0.,step/7680+origin-base_time))
    plan=[dict(阶段=title,首秒=sec(a),末秒=sec(b),动作号=idx,角度=0,首步=a,末步=b)for title,a,b,_,idx,_ in events]
    elapsed=sec(n)
    write(ready/'分段.json',dict(姿态Hz=24,进入秒=0.,阶段=plan,总步=n,完整秒=elapsed))
    x=raw(base/'digits.f32',24,4)
    w=np.linalg.norm(x[:,15:24].astype('d').reshape(-1,3,3),axis=2)[:,::-1]
    assert np.max(abs(w.max(0)-record['instant']))<1.e-4
    stats=dict(秒=elapsed,峰N=w.max(0).tolist(),任一超30秒=float((w.max(1)>30.).sum()/7680),窗口峰100msN=record['window100'])
    k,j=map(int,np.unravel_index(np.argmax(w),w.shape))
    event=dict(手指='F'+str(j+1),峰值=w[k,j],秒=sec(k),步=k,阶段=next(u[0]for u in events if u[1]<=k<u[2]),
               三指同刻N=w[k].tolist(),法向同刻N=x[k,:3][::-1].astype(float).tolist())
    write(ready/'峰值定位.json',dict(峰值事件={'对连接器合力N':event}))
    write(ready/'载荷限值.json',dict(全程=stats,触及法兰=False))
    write(ready/'校验清单.json',{k:z for k,z in names(ready).items()if k!='校验清单.json'})
    item=dict(name=t,variant='C',lab='地面',case='1693_uniform',level='原条件',code='01',receipt={'trial_manifest':sha(proof)},
      animation_input=sha(ready/'姿态.npz'),retained=sha(ready/'校验清单.json'),model=sha(cmodel(v)/'model_provenance.json'),
      force_check=dict(stop_min_N=record['min_stop_N']),forces=stats,hand_cable={'交叠记录数':None},elapsed=elapsed,grade='LAST_GRIP',reason='')
    write(e/'整程'/(t+'.json'),item)
    ref=W/'交付件/满针统一/P02';dest=ref.parent/'第四版末抓'
    assets=dest/'回放数据';assets.mkdir(parents=True,exist_ok=True)
    for k in ['腕座.js','硬件.js','接头-C.js','轨道.js','THREE_LICENSE.txt']:
        if not (assets/k).exists():shutil.copyfile(ref/'回放数据'/k,assets/k)
        assert sha(assets/k)==sha(ref/'回放数据'/k)
    text=(ref/'实手回放.html').read_text()
    text=text.replace('P02 · 满针','第四版 · 末抓短段').replace('满针装配与三指载荷','末抓短段 · 非整程').replace('满针验证.html','../P02/满针验证.html')
    text=text.replace('返回结果表','查看原地面整程').replace('全程','本段').replace('整程判定','本段统计')
    text=text.replace('J599 满针装配 · P02','第四版末抓 · 独立短段').replace('value="12" selected','value="12"').replace('value="1">1×','value="1" selected>1×')
    (dest/'实手回放.html').write_text(text)
    js=(ref/'回放数据/装配.js').read_text().replace('STOP_ROUTE:"预留路径冲突"','LAST_GRIP:"仅末抓 · 非整程",STOP_ROUTE:"预留路径冲突"')
    js=js.replace('　手线重叠 "+ee.handwire+" 帧','　第四版 · 从已握持状态起步').replace('全程','本段')
    js=js.replace('整程单指最高','本段单指最高').replace('P02 · 满针','末抓短段 · 未计入整程')
    js=js.replace('前段 1,920 Hz"+(ee.join==null?"":"　后段 7,680 Hz · 全桥 1 kHz")','旋紧 7,680 Hz · 全桥 1 kHz"')
    js=once(js,';e&&Hn.has("sec")',';u=0;d="hand";e&&Hn.has("sec")')
    (assets/'装配.js').write_text(js)
    out=导帧.pack(L,cmodel(v),ready,e,dest)
    write(e/'导帧'/(t+'.json'),out);导帧.publish(e,dest)
    write(e/'说明.json',dict(branch=branch,source=sha(proof),first=origin,first_wire_timestamp=base_time,
         duration_s=elapsed,max_error_mm=float(error),origin_offset_s=base_time-origin,program=sha(Path(__file__)),
         geometry=sha(assets/'接头-C.js'),tool=sha(assets/'腕座.js'),controls=sha(assets/'装配.js'),grade=False))
    print('segment',n,len(clock),elapsed,error,out['peak_fidelity_N'])
if __name__=='__main__':assert __debug__;create()
