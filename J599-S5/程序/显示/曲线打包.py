"""Read existing runs only, retain original states including event extrema.
Time is local to each experiment. No filtering/interpolated poses in the records.
Pack a browser-only copy. The original native traces stay in 验证.
"""
import hashlib,sys,gzip,json,base64,math,csv
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[2];v=root/'验证';output=root/'视图'
read=lambda x:json.loads(x.read_text())
zread=lambda x:np.load(x,allow_pickle=False)
index={}
def source(f):
    with f.open('rb') as file:index[f.relative_to(root).as_posix()]=hashlib.file_digest(file,'sha256').hexdigest()
    return f
def data(f):return read(source(f))
def write(f,object,name):
    text=json.dumps(object,ensure_ascii=False,separators=(',',':'),allow_nan=False,default=float)
    f.write_text('window.'+name+'='+text+';\n')
def encode(a):
    return base64.b64encode(gzip.compress(a.tobytes(),compresslevel=7,mtime=0)).decode('ascii')
def markup():
    out=[]
    for f in sorted((root/'构建/标识').glob('*.npz')):
        q=zread(source(f))
        n=f.stem
        out.append([n,'socket' if n.startswith('S20')else'plug'if n.endswith('ink')else'ring',
                   encode(q['v'].astype('<f4')),encode(q['f'].astype('<u4'))])
    write(output/'印字.js',out,'PRINTS')
# t, D, x, relative spindle spin(+cw), input, speed, thread, shoulder,
# cam N, back axial N, front N, shield axial, seal, pins, pairs, xy,
# body quaternion wxyz, global heading, ramp lift, thread+front+back torque, imposed axial N.
fields='t d x spin m w thread seat cam back front shield seal pins pairs tx ty qw qx qy qz ang h mt mf mb axial'.split()
def thin(x,rate,ext,anchors=()):
    assert np.isfinite(x).all() and min(np.diff(x[:,0]))>0
    keep=set(np.searchsorted(x[:,0],np.arange(0,x[-1,0],1/rate)).tolist())
    keep.update([0,len(x)-1]);keep.update(anchors)
    # Include extrema within every block, important for narrow contact peaks.
    block=max(1,round(.04*len(x)/max(.06,x[-1,0])))
    for a in range(0,len(x),block):
        b=x[a:a+block,ext]
        for j in (b.argmin(0),b.argmax(0)):keep.update((a+j).tolist())
    y=x[np.array(sorted(keep),dtype=int)]
    for j in ext:assert np.min(y[:,j])==np.min(x[:,j]) and np.max(y[:,j])==np.max(x[:,j])
    assert y.shape[1]==len(fields)
    return dict(n=len(y),raw=len(x),a=encode(y.astype('<f4')))
def blank(n):
    a=np.zeros((n,len(fields)));a[:,17]=1.
    return a
def real(a):
    x=blank(len(a)); x[:,:26]=a[:,[0,1,2,20,5,4,6,7,11,64,63,51,50,49,8,77,78,79,80,81,82,3,62,46,47,48]]
    x[:,26]=a[:,26];return x
def bare():
    out={}
    f=v/'单插头三维'
    q=data(f/'单插头.json')
    for r in q['cases']:
        if r['hz']!=15360:continue
        key=f"{r['force_N']:+.0f}N_{r['dir']}"
        a=zread(source(f/(key+'_15360.npz')))['trace']
        x=blank(len(a));x[:,[0,2,3,4,5,8,10,21,22]]=a[:,[0,3,1,5,2,11,9,1,8]]
        x[:,9]=a[:,10]+a[:,11] # sum normal, NOT axial in this fixed-body test
        x[:,26]=r['force_N'];x[:,0]-=a[0,0]
        picks=[int(np.argmin(abs(abs(np.degrees(a[:,1]))-p)))for p in r['torque_peaks_deg']]
        out[key]=dict(stats=r,**thin(x,240,[2,4,5,8],picks))
    return out
def reversal(k):
    d=v/'同轴/换向'
    q=data(d/(k+'_128000.json'));z=zread(source(d/(k+'_128000.npz')))
    r=dict(inputs=q['loads'],init=q['start']['actual_deg'])
    for key,category in zip(['free','fixed','alone'],['自由','夹紧本体','单插头']):
        pull=category+'_推拉'
        if key!='alone':
            a=np.concatenate([z[category+s]for s in ['_脉冲','_小扭矩','_推拉','_仅撤轴力']])
        else:a=z[pull]
        x=blank(len(a));x[:,0]=np.arange(1,len(x)+1)*.001
        x[:,[1,2,3,4,5,6,8,9,10,11,14,21]]=np.column_stack([a[s]for s in ['D','setback','theta','drive','omega','normal_thread','normal_cam','normal_back','normal_front','shield_drag','pin_pairs','theta']])
        x[:,4]/=1000.
        start=0 if key=='alone'else 10030
        x[start:start+10000,26]=np.repeat([35,-35]*5,1000)
        ix=np.arange(0,10000,1000)+start; ix=np.r_[ix,ix+999]
        if key!='alone':
            x=np.vstack((x[:1].copy(),x));ix=ix+1;ix=np.r_[ix,0,30,10030,20030];ini=q['start'];s=ini['state']
            x[0,:]=0;x[0,17]=1;x[0,[1,2,3,6,10,11,21]]=[ini['D_mm'],ini['x_mm'],s[3],ini['thread_N'],ini['front_N'],ini['emi_drag_N'],s[3]]
        else:x[:,0]-=.001
        r[key]=dict(**thin(x,105,[2,4,8],ix),stages=[s for s in q['stages']if s['group']==category])
    if k=='A':
        f=v/'三维换向';src=zread(source(f/'实牙换向.npz')); stats=data(f/'实牙换向.json')
        x=real(np.vstack((src['approach'][-1],src['reverse'])));x[:,0]-=x[0,0]
        r['spatial']=dict(**thin(x,185,[2,4,6],np.r_[0:231:8,230]),stats=stats)
    return r
def series(k):
    f=v/'三维';name=k+'_7680'
    s=data(f/(name+'_读数.json'));z=zread(source(f/(name+'.npz'))); a=z['trace']
    anchors=[s['first_thread_step'],s['first_stop_step'],s['start_reverse_step']-1,s['start_reverse_step'],s['last_thread_step'],np.argmax(a[:,7]),np.argmax(a[:,5]),np.argmin(a[:,5]),np.argmax(a[:s['first_stop_step'],5])]
    for r in s['loaded_rear']+s['after_thread']:anchors+=[r[y]for y in ['first_step','last_step','peak_step']]
    for r in s['unwind_low']:anchors.append(r['step'])
    # Distinguish the centre datum from a tilted rim. Keep any extension separate.
    extra=None
    path=v/'退出'/(name+'_原驱动.npz')
    if path.exists():
        ev=zread(source(path))['trace'];meta=data(path.with_suffix('.json'))
        extra_values=real(np.vstack([a[-1],ev]))
        extra_values[:,26]=np.r_[a[-1,19],ev[:,19]]
        # Axial-command slot is repurposed for recorded guide + inlet N only during this tail.
        extra=dict(**thin(extra_values,450,[1,4,7,26]),stats=meta)
    main=thin(real(a),180,[2,4,5,6,7,8,12,13],anchors)
    q=data(v/'同轴'/(k+'_同轴.json'))
    limits={}
    for u in ['150','参考'] if k=='C'else['150']:
        nm=k+'_'+u
        j=data(v/'限扭'/(nm+'.json'))
        w=zread(source(v/'限扭'/(nm+'.npz')))['trace']
        limits[u]=dict(**thin(real(w),230,[1,4,7]),stats=j)
    extended={}
    for u in ['自由','150']:
        base=v/'长保持'/(k+'_'+u)
        if not base.with_suffix('.npz').exists():continue
        tr=zread(source(base.with_suffix('.npz')))['trace']
        meta=data(base.with_suffix('.json'))
        extended[u]=dict(**thin(real(tr),160,[1,4,7]),stats=meta)
    ins=np.loadtxt(source(v/'插芯'/(k+'_插芯.csv')),skiprows=1,delimiter=',')
    # The 12-digit CSV rounds coincident table/scan depths to the same text.
    dup=np.flatnonzero(np.diff(ins[:,0])==0)
    if dup.size:assert abs(ins[dup]-ins[dup+1]).max()<1e-7
    ins=ins[np.r_[True,np.diff(ins[:,0])>0]]
    x=blank(len(ins));x[:,0]=ins[:,0]-ins[0,0]
    x[:,[1,13,12,11,14,26]]=ins[:,[0,1,2,3,6,5]]
    # In the insert-only view slots mt / mf carry reference peripheral / face seal loads.
    x[:,[23,24]]=ins[:,[9,8]]
    xx=thin(x,160,[11,12,13,26],[np.argmax(x[:,13]),np.argmax(x[:,26])])
    insSummary=data(v/'插芯'/(k+'_插芯.json'))['tests'][0]
    return dict(main=main,extra=extra,s=s,cx={j:q[j]for j in ('preseat_peak_Nm','hold_min_shoulder_N','hold_pairs','start_peak_Nm','loaded_reverse_ramps','last_force_deg','contact_to_clear_deg')},limits=limits,longHold=extended,gap=reversal(k),insert=xx,insSummary=insSummary)
def pack():
    markup();mass=data(root/'模型/mass.json')
    obj={'fields':fields,'bare':bare(),'mass':mass,'mach':data(root/'模型/spec.json')['ratchet']}
    for k in 'ABC':obj[k]=series(k)
    write(output/'记录.js',obj,'MEASURE')
    out=v/'图像';out.mkdir(exist_ok=True);(out/'曲线来源.json').write_text(json.dumps(index,ensure_ascii=False,indent=2)+'\n')
    print('sources',len(index),'series',[(k,obj[k]['main']['n']) for k in 'ABC'])
if __name__=='__main__':pack()
