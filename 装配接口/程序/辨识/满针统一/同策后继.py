"""Follow an ungraded short experiment on the exact same binary.
Replay its last unload and compare every physical and sensor row with
the original. No result splicing, no merit if any prefix fails."""
from 试段 import *
def run(v,t,mode,j,k,last):
    assert k==j+5 and last>k
    p,g,o=paths(v,t)
    src,old,ev=points(v,t,j,k,mode)
    summary=read(ev);prior=read(src/'登记.json');assert not summary['score'] and not summary['release']
    assert prior['case']==t and prior['end']==k and prior['start']==j
    lib=tool(v,mode);build=read(lib.parent/'build.json')
    assert prior['program']==build and sha(lib)==build['binary']
    key=idname(t,j+1,last);x=D/v/'后继'/mode/key
    d=x/'记录';base=x/t
    f=old/f'trace.csv.rest_{j+1}';state=Path(str(f)+'.ctrl')
    assert f.exists()and state.is_file()
    safety(D,307)
    assert not d.exists()
    inputs={}
    for q,h in prior['inputs'].items():
        if 'trajectory.csv.at_'in q:continue
        dst=base/q;dst.parent.mkdir(exist_ok=True,parents=True)
        dst.symlink_to(p/q);assert sha(dst)==h
        inputs[q]=h
    for q,z in [('',f),('.ctrl',state)]:
        dest=base/'finish'/('trajectory.csv.at_'+str(j+1)+q)
        dest.symlink_to(z);inputs[dest.relative_to(base).as_posix()]=sha(dest)
    d.mkdir()
    write(x/'登记.json',dict(v=v,t=t,method=mode,inputs=inputs,code=sha(Path(__file__)),profile=build,previous=sha(ev),grade=False))
    os.environ.update(J35_LAST_SLICE=str(last),J35_SLICE=str(prior['reverse']))
    print(v,t,mode,j+1,last,'unscored',flush=True)
    call(cmodel(v),base,d,j+1,lib)
    first=lines(old/'trace.csv.forces')[0];assert int(first['index'])==j
    n=int(first['steps']);begin=int(np.searchsorted(raw(old/'trace.csv.guard',78)[:,0],raw(d/'trace.csv.guard',78)[0,0]))
    pre=prior['pre_steps']
    assert begin==(pre+n)//32-pre//32
    streams={}
    for q,w,stride in [('2.f64',22,1),('thread.f64',18,1),('trace.csv.guard',78,32),('trace.csv.sensing',14,32),
                       ('trace.csv.poses',31,1),('trace.csv.mesh',4,1)]:
        a=raw(old/q,w)[(pre+n)//stride-pre//stride:];b=raw(d/q,w)
        assert len(b)>=len(a)>0 and np.array_equal(a.view('u8'),b[:len(a)].view('u8')),q
        streams[q]=dict(trusted=len(a),actual=len(b),sha=sha(d/q))
    forces=raw(d/'2.f64',22);h=raw(d/'thread.f64',18)
    votes=lines(d/'trace.csv.regrasp');actions=lines(d/'trace.csv.forces')
    assert len(h)==len(forces)==sum(int(e['steps'])for e in actions if int(e['index'])>=0)
    proof=bool(any(int(a['release'])for a in votes)and actions[-1]['index']=='-1'and int(actions[-1]['steps'])==23040 and
        (h[-23040:,9:11]>0).all()and (h[-23040:,13]==128).all()and (h[-23040:,14]>0.).all()and not forces[-23040:,[4,10,16,9,15,21]].any())
    entry=dict(version=v,trial=t,mode=mode,start=j+1,until=last,source=sha(ev),registration=sha(x/'登记.json'),tag='unscored',
        streams=streams,peaks=forces[:,7:20:6][:,::-1].max(0).tolist(),end=h[-1,16],max_seat=h[:,10].max(),
        alerts=lines(d/'trace.csv.events'),votes=votes,inspect=proof,segments=blocks(d))
    write(O/v/'后继'/mode/(key+'.json'),entry)
    print('matched',streams['2.f64']['trusted'],'end',entry['end'],entry['max_seat'],'alerts',len(entry['alerts']),np.round(entry['peaks'],2),proof)
    for r in entry['segments']:print(r['index'],round(r['advance_mm'],5),round(r['relative_deg'],3),round(r['torque100_Nm'],3))
if __name__=='__main__':assert __debug__;run(*sys.argv[1:4],*map(int,sys.argv[4:]))
