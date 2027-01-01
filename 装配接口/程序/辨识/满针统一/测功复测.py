"""A same-grip two-action trial for measurement and release. Start at the
ordinary post-turn hold (with all its state); no access to prior or future
truth during the closed loop. Acceptance remains explicitly unavailable.
"""
from 瞬态对照 import *
from 受力全窗 import worst
def verify(which,mode):
    assert which in ('near','original')
    v,t='P56','C_L01'
    base=D/v/'抵肩窗口'/which/'monotone_stop_69120_198';src=base/'记录'
    ref=O/v/'抵肩窗口'/which/(base.name+'.json')
    source=read(ref);assert source['hold']and source['record']==sha(base/'登记.json')
    p,g,o=paths(v,t)
    parent=D/v/'测功节奏'/which;reports=O/v/'测功节奏'/which
    x=parent/mode;d=x/'记录';root=x/t
    reference=reports/'monotone_stop.json'
    if mode!='monotone_stop':
        z=read(reference)
        assert z['equal']and z['input']==sha(ref)
    if not d.exists():
        safety(D,306)
        x.mkdir(parents=True);root.mkdir()
        seeds={}
        for item in ['input.json','harness.json','wire_contact.json','start/live.mjb','start/arm.mjb','start/carry.npz',
                 'pickup/prefix.json','pickup/depth.npz','finish/request.json','finish/trajectory.csv.at_194','finish/trajectory.csv.at_194.ctrl']:
            h=root/item;h.parent.mkdir(parents=True,exist_ok=True)
            source_path=(src/Path(item).name.replace('trajectory.csv.at','trace.csv.rest'))if '.at_194'in item else p/item
            h.symlink_to(source_path);seeds[item]=sha(h)
        assert not read(src/'run.json')['warnings']
        b=tool(v,mode)
        assert read(b.parent/'build.json')['binary']==sha(b)
        if mode=='monotone_stop':assert read(b.parent/'build.json')['program']==read(base/'登记.json')['program']['driver']
        os.environ.update(J35_LAST_SLICE='195',J35_SLICE='0')
        d.mkdir()
        write(x/'登记.json',dict(which=which,score=False,program=read(b.parent/'build.json'),history=seeds,original=sha(ref),script=sha(Path(__file__)),time=now()))
        print('regrasp proof',which,mode,flush=True)
        call(cmodel(v),root,d,194,b)
    meta=read(x/'登记.json')
    assert all(sha(root/k)==val for k,val in meta['history'].items())
    assert not read(d/'run.json')['warnings']and sha(ref)==meta['original']
    old=lines(src/'trace.csv.forces')
    before=int(old[0]['steps'])
    rows=lines(d/'trace.csv.forces')
    assert [int(y['index'])for y in rows]==[194,195]
    span=sum(int(a['steps'])for a in old[1:3])
    hist={}
    for file,w,s in sources:
        assert sha(src/file)==source['streams'][file]['raw']
        orig=raw(src/file,w);b=raw(d/file,w)
        if s==1:a=orig[before:before+span]
        else:a=orig[(orig[:,1]>=194)&(orig[:,1]<=195)]
        lim=min(len(a),len(b))
        ind=np.flatnonzero((a[:lim].view('u8')!=b[:lim].view('u8')).any(1))
        n=int(ind[0])if len(ind)else lim
        hist[file]=dict(same=n,prior=len(a),new=len(b),stamp=sha(d/file))
    equal=all(i['same']==i['prior']==i['new']for i in hist.values())
    h=raw(d/'thread.f64',18);u=raw(d/'2.f64',22);f=u[:,[19,13,7]]
    assert len(h)==len(f)==sum(int(z['steps'])for z in rows)
    config=lines(src/'trace.csv.qualification')[-1]
    probe=lines(d/'trace.csv.reserve')[-1]
    assert config['turn']==probe['turn']=='193'
    challenge=float(probe['arm_roll_deg'])
    threshold=float(config['reference_Nm'])*(max(0.,challenge)+.20)*np.pi/180.
    diff=1000.*(float(probe['net_work_J'])-threshold)
    audit=dict(input=sha(ref),code=meta['program']['program'],reference=sha(reference)if mode!='monotone_stop'else None,
        who=which,scored=False,source=sha(x/'登记.json'),history=meta['history'],channels=hist,equal=equal,pre_s=before,
        final_mm=h[-1,16],min_shoulder=h[:,10].min(),min_thread=h[:,9].min(),min_pairs=h[:,13].min(),events=lines(d/'trace.csv.events'),
        peak=f.max(0).tolist(),max_100ms=[worst(y,100)[0]for y in f.T],net_J=float(probe['net_work_J']),required_J=threshold,
        gap_mJ=diff,diagnostic=probe,hold_packets=int(rows[0]['steps']),duration_steps=len(h))
    write(reports/(mode+'.json'),audit)
    print(which,mode,'same',equal,[z['same']for z in hist.values()],'work margin mJ',round(diff,4),'forces',np.round(audit['peak'],3),'alarms',len(audit['events']))
    if mode=='monotone_stop':
        assert equal and abs(threshold-float(config['required_J']))<1.e-12 and abs(audit['net_J']-float(config['actual_work_J']))<1.e-12
if __name__=='__main__':assert __debug__;verify(*sys.argv[1:])
