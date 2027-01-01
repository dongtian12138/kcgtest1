"""Separate full runs from bounded suffix comparisons. Every row uses an
independently integrated contact history. Prefix+suffix metrics are used
only to compare the same forward stroke after perturbation."""
from 进度 import *
from 瞬态对照 import sources
def evaluate(v,t,j,mode,lo,hi):
    base=O/v/'瞬态'/f'{t}_{j}'
    evidence=base/f'{mode}_{lo}_{hi}.json'
    z=read(evidence)
    assert not z['scored'] and z['start']==lo
    dst=D/evidence.relative_to(O).with_suffix('')
    r=read(dst/'登记.json');assert sha(dst/'登记.json')==z['registration']
    size=(r['total']+31)//32*32
    source=base/f'exact_0_{size}.json'
    proof=read(source);check=read(base/f'exact_{lo}_{size}.json')
    assert check['exact'] and proof['exact'] and r['station']==proof['station']==check['station']
    assert proof['stop']==r['total'] and r['seam']==sha(source)
    root=D/source.relative_to(O).with_suffix('')/'记录'
    assert sha(root/f'trace.csv.dynamic_{lo}')==proof['states'][f'trace.csv.dynamic_{lo}']
    d=dst/'记录';force=lines(d/'trace.csv.forces')
    arrays={}
    for name,w,stride in sources:
        assert proof['physical'][name]['test']==sha(root/name)
        assert z['physical'][name]['test']==sha(d/name)
        if name not in ('2.f64','thread.f64','trace.csv.sensing','trace.csv.guard'):continue
        before=raw(root/name,w);after=raw(d/name,w)
        skip=(r['physical_begin']+lo)//stride-r['physical_begin']//stride
        arrays[name]=(before,np.concatenate([before[:skip],after]))
    rows=[]
    for i in (0,1):
        a,h,m,g=[arrays[k][i]for k in ('2.f64','thread.f64','trace.csv.sensing','trace.csv.guard')]
        assert len(a)==len(h) and len(g)==len(m) and np.max(abs(np.diff(m[:,0])-32))==0
        assert np.allclose(a[0,0],arrays['2.f64'][0][0,0])
        torque=a[:,8:21:6].sum(1)*.001
        avg=np.cumsum(np.r_[0,torque]);touch=(avg[768:]-avg[:-768])/768.
        F=a[:,[19,13,7]];z1=np.cumsum(np.vstack([np.zeros(3),F]),axis=0)
        rows.append(dict(role=('original','candidate')[i],steps=len(h),t_s=len(h)/7680.,
              start_h=h[0,16],end_h=h[-1,16],x_mm=h[-1,16]-h[0,16],spin=float(np.rad2deg(a[-1,3]-a[0,3])),
              arm=m[0,5]-m[-1,5],command=m[0,10]-m[-1,10],torque100=touch.max(),grip_max=F.max(0).tolist(),
              grip100=((z1[768:]-z1[:-768])/768.).max(0).tolist(),pins_min=int(h[:,13].min()),stop=h[:,10].max(),
              flange_steps=int(np.count_nonzero(a[:,[9,15,21]].sum(1)))))
    return dict(v=v,t=t,grasp=j,program=r['candidate']['assembly']['program'],same_initial=proof['station'],
           main=sha(source),check=sha(base/f'exact_{lo}_{size}.json'),evidence=sha(evidence),grips=rows,
           first_changed=lo+z['physical']['2.f64']['common']+1 if not z['exact']else None,
           samples=z['stop'],end_recorded=bool(force and int(force[-1]['index'])==j),alerts=len(z['events']),
           diagnosis=z['admission'],scored=False)
def build():
    runs=[]
    for v in ('P55','P56','P57','P58'):
        for path in sorted((O/v/'瞬态').glob('C_L*/[a-z]*.json')):
            mode,lo,hi=path.stem.rsplit('_',2)
            if mode=='exact':continue
            t,j=path.parent.name.rsplit('_',1)
            x=evaluate(v,t,int(j),mode,int(lo),int(hi))
            x['name']=mode
            runs.append(x)
            if mode.startswith('continuous'):
                a,b=x['grips'];print(v,t,mode,round(a['command'],3),round(b['command'],3),round(b['spin'],3),b['end_h'],round(max(b['grip_max']),2),x['alerts'])
    write(O/'末段短段汇总.json',dict(script=sha(Path(__file__)),diagnostic=True,samples=runs))
    f=O/'末段短段汇总.csv'
    with f.open('w',encoding='utf-8-sig',newline='')as stream:
        w=csv.writer(stream,lineterminator='\n')
        w.writerow('条件 来源 动作 方案 完整动作 保护事件数 原末深度_mm 末深度_mm 指令角_deg 编码器角_deg 实转_deg 峰传矩100ms_Nm F1峰_N F2峰_N F3峰_N 最高100ms_N 同起点摘要'.split())
        for x in runs:
            a,b=x['grips']
            w.writerow([x['t'],x['v'],x['grasp'],x['name'],int(x['end_recorded']),x['alerts'],
               *[round(y,6)for y in (a['end_h'],b['end_h'],b['command'],b['arm'],b['spin'],b['torque100'],*b['grip_max'],max(b['grip100']))],
               x['same_initial']])
    print(len(runs),'unscored comparisons')
if __name__=='__main__':assert __debug__;build()
