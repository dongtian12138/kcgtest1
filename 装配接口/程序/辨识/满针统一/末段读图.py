"""A compact offline chart of individual measured actions. Read completed
pilots only. Velocity, pose and pressure are not used to drive a later run.
"""
from 进度 import *
from 控制身份 import identity
from 接触扇区 import get
from 分支复查 import audit as branch_check
from 受力全窗 import worst
import os
page=W/'交付件/满针统一'
def records():
    yield 'P58','同抓/indexed_seal/traction_view/C_L03_179_198',193,'微重力 1693 · 换抓后'
    yield 'P58','同抓/monotone_stop/index_view/C_L03_179_198',193,'微重力 1693 · 先前起握角'
    yield 'P57','同抓/continuous_drive+flank_span/indexed_span/C_L13_224_243',238,'地面 2034 · 观测后换抓'
    yield 'P57','同抓/continuous_drive/flank_span/C_L13_223_243',238,'地面 2034 · 原换抓'
    yield 'P55','同抓/monotone_stop/index_view/C_L05_179_198',193,'地面 1864 · 起握角'
    yield 'P55','同抓/monotone_stop/support_view/C_L05_179_198',193,'地面 1864 · 共同承载角'
    yield 'P56','试段/seal_mode/C_L01_178_198',193,'地面 1693 · 按触测切换'
    yield 'P55','同抓/seal_mode/phase_grid/C_L05_179_213',193,'地面 1864 · P62'
    yield 'P55','同抓/seal_mode/phase_grid/C_L05_179_213',208,'地面 1864 · P62 再握'
    yield 'P57','试段/indexed_seal/C_L13_208_243',223,'地面 2034 · P61'
    yield 'P57','试段/indexed_seal/C_L13_208_243',238,'地面 2034 · P61 再握'
    yield 'P58','同抓/indexed_seal+traction_view/phase_grid/C_L03_193_198',193,'微重力 1693 · P62'
    yield 'P59','同抓/seal_mode/full_sector/C_L17_179_213',193,'地面 2037 · 回摆角程'
    yield 'P57','同抓/indexed_seal/phase_grid/C_L13_239_258',253,'地面 2034 · P62 再进给'
    yield 'P57','同抓/indexed_seal+phase_grid/phase_grid/C_L13_254_273',268,'地面 2034 · P62 末抓'
    yield 'P59','同抓/seal_mode+full_sector/phase_grid/C_L17_209_228',223,'地面 2037 · P62 再握'
    for j in (193,208,223):
        yield 'P60','试段/phase_grid/C_L09_178_228',j,'地面 1867 · P62 动作 %d'%j
    # Label every same-origin comparison individually. When a longer
    # replay exists require the identical turn, and show just its continuation.
    from 起握与换面 import sources
    titles={'effort_entry':'圆柱估算','takeup_rate':'起握减速','palm_credit':'掌轴限差','flank_entry':'槽面预压','live_support':'实时共担','flank_normal':'按扭矩调压','flank_spring':'起握调压后稳握','coherent_return':'复核重新承载','coherent_rate':'按共担时长恢复','confirmed_seal':'触测复核握压','settled_share':'静止后查共担','rim_reserve':'带量化余量的复测','paired_window':'等待复核并选择视角','paired_view':'复测后选择视角','guided_unload':'按实测退腕量开指','clear_lift':'提早退腕后开指','sector_load':'按未确认角程调整握压','ready_load':'预热后按未确认角程调整握压','rebound_lift':'回弹低点后计量退腕','pivot_rim':'借助三指触测调平'}
    labs={'C_L05':'地面 1864','C_L17':'地面 2037','C_L03':'微重力 1693','C_L13':'地面 2034','C_L09':'地面 1867','C_L01':'地面 1693'}
    for v,t,a,b,lo,hi,j in sources():
        for name,title in titles.items():
            base=O/v/'同抓'/((a+'+' if a else '')+b)/name
            opts=sorted(base.glob(f'{t}_{j}_*.json'),key=lambda k:int(k.stem.split('_')[-1]))
            if not opts:continue
            if len(opts)>1:
                data=[read(q)for q in opts]
                turn=lambda h:next(u for u in h['grips']if u['index']==j)
                assert all(turn(y)==turn(data[0])for y in data)
            yield v,opts[-1].relative_to(O/v).with_suffix('').as_posix(),j,f'{labs[t]} · {title} · 动作 {j}'
    yield 'P60','同抓/phase_grid/confirmed_seal/C_L09_208_228',223,'地面 1867 · P63 下一抓'
    yield 'P60','同抓/phase_grid/paired_view/C_L09_208_228',223,'地面 1867 · 复测后选择视角 · 下一抓'
    for v,tag,actions,place in [
      ('P57','indexed_seal/confirmed_seal/C_L13_238_273',[238,253,268],'地面 2034 · 连续触测'),
      ('P59','confirmed_seal/guided_unload/C_L17_223_228',[223],'地面 2037 · 失载后静止复核'),
      ('P59','confirmed_seal/paired_view/C_L17_224_258',[238,253],'地面 2037 · 换抓后观测'),
      ('P59','confirmed_seal/sector_load/C_L17_208_228',[208,223],'地面 2037 · 按未确认角程握压'),
      ('P56','seal_mode/ready_load/C_L01_193_198',[193],'地面 1693 · 预热后按未确认角程握压')]:
        for step in actions:yield v,'同抓/'+tag,step,place+' · 动作 '+str(step)
    yield 'P56','同抓/seal_mode/confirmed_seal/C_L01_193_198',193,'地面 1693 · P63 同起点'
    yield 'P59','试段/live_support/C_L17_178_213',208,'地面 2037 · 实时共担跨抓'
    yield 'P55','试段/flank_entry/C_L05_178_213',208,'地面 1864 · 始终槽面预压'
    for start in (193,208):
        yield 'P55','试段/confirmed_seal/C_L05_178_213',start,f'地面 1864 · P63 动作 {start}'
    for start in (193,208,223):
        yield 'P59','试段/confirmed_seal/C_L17_178_228',start,f'地面 2037 · P63 动作 {start}'
def record(v,tag,j,name):
    folder=D/v/tag;d=folder/'记录'
    path=O/v/(tag+'.json')
    if not path.is_file():return
    q=read(path);receipt=read(d/'receipt.json');entry=read(folder/'登记.json')
    assert not entry['scored']and not receipt['scored'] and receipt['registration']==sha(folder/'登记.json')
    if tag.startswith('同抓'):
        assert not q['scored']and q['receipt']==sha(d/'receipt.json')
        data=q['grips'];held=q['held3']
    else:
        assert not q['score']and q['inputs']==receipt['registration']
        data=q['turns'];held=q['clear3']
    r=next((k for k in data if int(k['index'])==j),None)
    if r is None:return
    times=lines(d/'trace.csv.forces')
    n0=sum(int(x['steps'])for x in times if 0<=int(x['index'])<j)
    row=next(x for x in times if int(x['index'])==j)
    n=int(row['steps']);k=slice(n0,n0+n)
    a=get(v,d/'2.f64',22);h=get(v,d/'thread.f64',18)
    s=get(v,d/'trace.csv.sensing',14);s=s[s[:,1]==j]
    f=a[k,7:20:6][:,::-1];T=a[k,8:21:6].sum(1)*.001
    delta=np.rad2deg(a[k,3]-float(row['spin0']))
    event=[x for x in lines(d/'trace.csv.events')if int(x['index'])==j and int(x['event'])>0]
    alarms=lines(d/'trace.csv.events')
    mask=h[k,10]>0;hit=float((np.argmax(mask)+1)/7680.)if mask.any()else None
    peak=f.max(0);peak_time=(f.argmax(0)+1)/7680.
    mean=[worst(x,100)[0]for x in f.T]
    assert np.allclose(peak,r['hand_peak_N'],atol=.001)and np.allclose(mean,r['hand_100ms_N'],atol=.001)
    assert (np.abs(np.diff(a[k,0])-1/7680.)<1e-8).all()
    assert np.max(abs(h[k,10]))>=0. and len(s) and np.all(np.diff(s[:,0])==32)
    b=np.arange(0,n,32);z=np.minimum(b+32,n)
    raw=np.maximum.reduceat(f,b,axis=0)
    tm=np.add.reduceat(T,b)/(z-b)
    pos=np.maximum.reduceat(h[k,10],b)
    # Pair the final sample in each bin with the latest available encoder.
    end_tick=int(next(x['step']for x in lines(d/'trace.csv.policy') if x['index']==str(j)and x['record']=='turn'))
    sample=s[:,0]-(end_tick-n)
    idx=np.maximum(0,np.searchsorted(sample,z,side='right')-1)
    assert np.max(abs(z-sample[idx]))<=32
    x=np.column_stack([z/7680.,raw,tm,pos,h[k,16][z-1],delta[z-1],s[0,5]-s[idx,5]])
    assert np.array_equal(raw.max(0),peak)
    votes=lines(d/'trace.csv.qualification');proof=next((p for p in votes if p['turn']==str(j)),None)
    ok=bool(held and any(p['turn']==str(j)and int(p['release'])for p in lines(d/'trace.csv.regrasp')))
    if ok:
        assert len(h)>=23040 and (h[-23040:,13]==128).all()and (h[-23040:,9:11]>0).all()
        assert not a[-23040:,[4,10,16,9,15,21]].any()
    slot='通过本段保持'if ok else '本抓触发保护'if event else '已抵肩，未通过保持'if hit else'本抓未抵肩'
    if not ok and not event:
        if any(int(k['index'])>j and int(k['event'])>0 for k in alarms):slot='抵肩后触发保护' if hit else '后续动作触发保护'
        elif hit and not proof:slot='已抵肩，未测撤手'

    branch=branch_check(v,d,a,q)
    if branch['veto']:ok=False;slot=branch['veto']+'，已剔除'
    return dict(**branch,label=name,task=entry['case'],index=j,steps=n,closure=ok,state=slot,high=peak.tolist(),span=mean,
        segment_peak=float(a[:,[19,13,7]].max()),after_peak=float(a[n0+n:,[19,13,7]].max(initial=0.)),
        peak_time=peak_time.tolist(),shoulder=hit,first=float(row['depth0']),end=float(row['depth1']),real=delta[-1],
        yaw=s[0,5]-s[-1,5],hold=h[-23040:,10].min()if ok else None,raw=x.round(6).tolist(),
        event=[(int(e['step'])-end_tick+n)/7680. for e in event],proof=proof,actuator=entry['program']['program'],controller=identity(v,entry['program']),
        method=entry.get('candidate',entry.get('mode')),source=os.path.relpath(path,page),digest=sha(path))
def build():
    z=[q for q in (record(*a)for a in records())if q is not None]
    assert z and all(np.isfinite(a['raw']).all()for a in z)
    t=HERE/'末段时序.in'
    html=t.read_text()
    assert html.count('@SIGNAL@')==1
    dst=page/'末段时序.html'
    text=json.dumps(z,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    temp=dst.with_suffix('.new')
    temp.write_text(html.replace('@SIGNAL@',text.replace('</','<\\/')));temp.replace(dst)
    write(O/'视觉落指/图表核对.json',dict(template=sha(t),script=sha(Path(__file__)),html=sha(dst),scored=False,
          series=[{k:x for k,x in p.items()if k not in ('raw','proof')} for p in z]))
    print('charted',len(z),'actions',sum(p['steps']for p in z),'steps')
if __name__=='__main__':assert __debug__;build()
