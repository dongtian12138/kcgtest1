"""Start with a real saved regrasp, no intervening breakpoints or filter
imports. Check the independent solution against the two diagnostic windows
only after it has finished. Never score as an assembly from tray pickup.
"""
from 抵肩窗口 import entry,version,tag,folder,reports,tool,call,cmodel,raw,sources,read,lines,write,safety,sha,D,O,np,os,sys,Path,now
from 受力全窗 import worst

def verify(which,method='monotone_stop',lo=69120,end=198):
    root=entry(which)[0]
    begin=folder/which/'slip_damper_0_193/记录'
    key=f'{method}_{lo}_{end}'
    enddir=folder/which/key/'记录'
    x=folder/which/f'{method}_direct_{end}'
    note=reports/which/f'{method}_direct_{end}.json'
    d=x/'记录'
    station=root/'finish/trajectory.csv.at_193'
    check=read(enddir.parent/'登记.json')
    assert check['origin']==sha(station) and not check['scored']
    if not d.exists():
        safety(D,307)
        binary=tool(version,method)
        spec=read(binary.parent/'build.json')
        assert spec['program']==check['program']['driver']and spec['binary']==sha(binary)
        assert not any(k.startswith('LOCAL_DIAGNOSTIC_')for k in os.environ)
        os.environ.update(J35_LAST_SLICE=str(end),J35_SLICE='0')
        d.mkdir(parents=True)
        write(x/'登记.json',dict(origin=sha(station),controller=spec,clock=now(),script=sha(Path(__file__)),scored=False))
        print('uninterrupted from grip start',which,flush=True)
        call(cmodel(version),root,d,193,binary)
    log=read(d/'run.json')
    assert not log['warnings']
    a=read(x/'登记.json')
    assert a['origin']==sha(station) and a['controller']['program']==check['program']['driver']
    result=read(reports/which/(key+'.json'));ref=read(reports/which/'slip_damper_0_193.json')
    stats={}
    for name,w,s in sources:
        z=raw(d/name,w);b=raw(begin/name,w)[:lo//s];e=raw(enddir/name,w)
        assert sha(begin/name)==ref['streams'][name]['raw'] and sha(enddir/name)==result['streams'][name]['raw']
        assert len(b)==lo//s
        def common(a,c):
            n=min(len(a),len(c))
            q=np.flatnonzero((a[:n].view('u8')!=c[:n].view('u8')).any(1))
            return int(q[0])if len(q)else n
        stats[name]=dict(rows=len(z),prior=common(z,b),after=common(z[lo//s:],e),
            identical=len(z)==len(b)+len(e) and common(z,b)==len(b)and common(z[lo//s:],e)==len(e),sha=sha(d/name))
    ok=all(k['identical']for k in stats.values())
    b=raw(d/'2.f64',22)[:,[19,13,7]];h=raw(d/'thread.f64',18)
    proof=read(O/version/'同握抗扰'/(which+'_'+key+'.json'))
    assert proof['receipt']==sha(reports/which/(key+'.json'))
    out=dict(controller=a['controller']['program'],uninterrupted=True,prior=sha(x/'登记.json'),fresh_from_tray=False,score=False,
       matching=ok,streams=stats,measured_peaks_N=b.max(0).tolist(),mean_max_100ms=[worst(x,100)[0]for x in b.T],steps=len(h),terminal_mm=h[-1,16],
       comparison=proof['diagnostic_grip'],window_receipt=sha(O/version/'同握抗扰'/(which+'_'+key+'.json')),events=lines(d/'trace.csv.events'),
       release=lines(d/'trace.csv.regrasp'),depart=lines(d/'trace.csv.departure'))
    write(note,out)
    print('independent',which,ok,len(h),np.round(out['measured_peaks_N'],3),out['comparison'],len(out['events']))
    assert ok and proof['peak_N']==out['measured_peaks_N'] and proof['peak100']==out['mean_max_100ms']
    assert out['release']==proof['votes']and out['events']==proof['alarms']

if __name__=='__main__':assert __debug__;verify(*sys.argv[1:])
