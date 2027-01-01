"""Two-action test of a common, hardware-timed pressure preview.
Restore the post-turn/pre-test state, repeat unmodified, compare all
signals, and only then enable a change. Neither run can earn a grade.
"""
from 试段 import *
from 临界复算 import sources
from 受力全窗 import worst
from 接触扇区 import get
def anchors():
    return {
        'nominal':('P56','C_L01',193,'抵肩窗口/original/filtered_profile_69120_198','filtered_profile'),
        'near':('P56','C_L01',193,'抵肩窗口/near/filtered_profile_69120_198','filtered_profile'),
        'uniform':('P55','C_L05',193,'旋进快窗/C_L05_193_monotone_stop+support_view/steady_profile_88320_198','steady_profile'),
        'edge':('P57','C_L13',238,'旋进快窗/C_L13_238_continuous_drive+flank_span+indexed_span/grip_work_42240_243','grip_work'),
        'bearing':('P55','C_L05',208,'同抓/seal_mode+phase_grid/coherent_rate/C_L05_208_213','coherent_rate'),
        'local':('P59','C_L17',223,'同抓/seal_mode+full_sector+phase_grid/flank_normal/C_L17_223_228','flank_normal'),
        'edge2':('P57','C_L13',268,'同抓/indexed_seal+phase_grid/phase_grid/C_L13_254_273','phase_grid'),
        'orbit':('P58','C_L03',193,'同抓/indexed_seal+traction_view/phase_grid/C_L03_193_198','phase_grid')}
def trial(entry,policy):
    assert entry in anchors() and policy in ('original','preview','fall')
    v,t,j,tag,control=anchors()[entry]
    p,g,o=paths(v,t);base=D/v/tag;parent=base/'记录';signature=O/v/(tag+'.json')
    evidence=read(signature)
    assert not evidence.get('scored',evidence.get('graded'))
    log=read(base/'登记.json');assert not log.get('scored',log.get('score'))
    proof=lines(parent/'trace.csv.qualification')[-1]
    assert int(proof['turn'])==j and int(proof['current']) and int(proof['challenge_n'])==600
    assert lines(parent/'trace.csv.departure')[-1]['observed']=='CLEAR'
    key=Path('测功包络')/entry/policy
    node=D/v/key;root=node/t;d=node/'记录';out=O/v/key.with_suffix('.json')
    original=out.with_name('original.json')
    state=parent/f'trace.csv.rest_{j+1}'
    pulse=parent/'trace.csv.reserve'
    if policy!='original':
        baseline=read(original)
        assert baseline['exact'] and baseline['source']==sha(signature)and baseline['initial']==sha(state)
    if not d.exists():
        safety(D,306)
        method={'original':'','preview':'probe_early_','fall':'probe_fall_'}[policy]+control
        solver=tool(v,method);request=read(solver.parent/'build.json')
        if policy=='original':
            assert request['program']==log['program'].get('driver',log['program'].get('program'))
        else:
            old=(D/v/'短测库'/control/'slice.cpp').read_text()
            new=(D/v/'短测库'/method/'slice.cpp').read_text()
            if policy=='fall':
                from 测功节奏 import unwind
                assert unwind(old)==new
                from 持握 import change_pinch
                base=(cmodel(v)/'control/load_guard.hpp').read_text()
                assert change_pinch(method,base)==change_pinch(control,base)
                expected=hashlib.sha256(change_pinch(control,base).encode()).hexdigest()
                assert request.get('regulator',sha(cmodel(v)/'control/load_guard.hpp'))==expected
            else:
                note="""                    // Request the same pressure in advance of the known speed
                    // profile, compensating the base filter in the supervisor.
"""
                new=once(new,note,"")
                assert once(new,'(age+.09+.095)/transfer_j::move_s','age/transfer_j::move_s')==old
        assert solver.exists() and request['binary']==sha(solver)
        assert not node.exists();d.mkdir(parents=True)
        files=['input.json','harness.json','wire_contact.json','start/live.mjb','start/arm.mjb','start/carry.npz',
           'pickup/prefix.json','pickup/depth.npz','finish/request.json']
        if (p/'orbit.json').is_file():files.append('orbit.json')
        inputs={q:p/q for q in files}
        for ext in ('','.ctrl'):inputs[f'finish/trajectory.csv.at_{j+1}'+ext]=Path(str(state)+ext)
        for k,f in inputs.items():
            name=root/k;name.parent.mkdir(exist_ok=True,parents=True);name.symlink_to(f)
        write(node/'登记.json',dict(entry=entry,base=tag,policy=policy,program=request,j=j,files={k:sha(f)for k,f in inputs.items()},
             actual_source=sha(signature),score=False,code=sha(Path(__file__)),utc=now()))
        os.environ.update(J35_SLICE='0',J35_LAST_SLICE=str(j+2))
        print(entry,policy,'two actions',flush=True)
        call(cmodel(v),root,d,j+1,solver)
    assert not read(d/'run.json')['warnings']
    doc=read(node/'登记.json')
    assert all(sha(root/k)==h for k,h in doc['files'].items())
    r=lines(d/'trace.csv.forces');prior=lines(parent/'trace.csv.forces')
    assert len(r)==2 and [int(a['index'])for a in r]==[j+1,j+2]
    n=int(r[0]['steps']);first=sum(int(y['steps'])for y in prior if 0<=int(y['index'])<j+1)
    end=first+sum(int(y['steps'])for y in prior if int(y['index'])in [j+1,j+2])
    history={}
    for k,w,s in sources:
        q=get(v,parent/k,w);new=raw(d/k,w)
        original_rows=q[first:end] if s==1 else q[np.isin(q[:,1],[j+1,j+2])]
        m=min(len(original_rows),len(new))
        ix=np.flatnonzero((original_rows[:m].view('u8')!=new[:m].view('u8')).any(1))
        history[k]=dict(first=int(ix[0])if len(ix)else m,rows=len(new),baseline=len(original_rows),sha=sha(d/k),
                        earlier=hashlib.sha256(memoryview(original_rows)).hexdigest())
    same=all(h['first']==h['rows']==h['baseline']for h in history.values())
    e=lines(d/'trace.csv.reserve');assert len(e)==1
    a=e[0];level=float(proof['reference_Nm']);need=(float(a['arm_roll_deg'])+.20)*math.pi/180.*level
    y=raw(d/'2.f64',22);h=raw(d/'thread.f64',18);F=y[n:,[19,13,7]]
    assert len(h)==len(y)==n+int(r[1]['steps'])
    info=dict(v=v,t=t,entry=entry,reference=control,policy=policy,source=sha(signature),initial=sha(state),label=sha(node/'登记.json'),
      independent=False,scored=False,exact=same,channels=history,elapsed_steps=len(y),active=int(a['active']),usable=int(a['valid']),
      work_mJ=1000*float(a['net_work_J']),required_mJ=1000*need,margin_mJ=1000*(float(a['net_work_J'])-need),
      force=F.max(0).tolist(),peak100=[worst(c,100)[0]for c in F.T],above30_ms=(np.count_nonzero(F>30.,0)/7.68).tolist(),
      seat_min_N=h[:,10].min(),loaded=int(h[:,13].min()),events=lines(d/'trace.csv.events'),test=a,archive=sha(pulse))
    print(entry,policy,len(y),same,np.round(info['force'],3),np.round(info['peak100'],3),round(info['margin_mJ'],4),round(info['seat_min_N'],3),len(info['events']),flush=True)
    if policy=='fall':
        # The falling edge occurs after more than a second of identical
        # probe motion. Check it in every independent logged channel.
        for k,w,stride in sources:
            assert history[k]['first']>=(n+7680)//stride-1
    if policy=='original':
        assert same and abs(float(a['net_work_J'])-float(proof['actual_work_J']))<1.e-12
        assert abs(need-float(proof['required_J']))<1.e-12
    write(out,info)
if __name__=='__main__':assert __debug__;trial(*sys.argv[1:])
