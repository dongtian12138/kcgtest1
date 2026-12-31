"""Measured-force projection, single comparison at the beginning of a
loaded grip. The two continuations use the same original finger stiffness
estimator and identical arm and safety envelopes. Capture assumptions
are logged with the pre-existing commands, not with contact truth."""
from pathlib import Path
import sys,os,math,json,ctypes,shutil,datetime
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 续到撤手 import run,once,table,sha,read
g='control/load_guard.hpp';c='finish/continuous.cpp'
def project(s):
    key='                if(x.proof){'
    return once(s,key,'''                // The arm already limits progress above 21.4 N. Do not
                // consume that same force twice as both radial grip and
                // useful tangential or axial force. Preserve the original
                // 0.55 Nm proof floor and the differential protective law.
                if(flat_finish && turn && x.close){
                    const double nonradial2=(dot(e.side,e.side)+dot(e.axial,e.axial))/3.;
                    const double light=.55/(3.*mu*radius*.001);
                    nominal=std::clamp(std::sqrt(std::max(0.,21.4*21.4-nonradial2)),light,19.6);
                }
'''+key)
def legacy(d,v,before,trial):
    a=read(v/'随环/同起点回握.json')
    assert a['admissible'] and a['after']['receipt']==sha(before/'receipt.json')
    prev=table(before/'trace.csv.pair')[0];view=table(before/'trace.csv.clock')[0]
    assert prev['turn']==view['old']=='118'and prev['open']=='123'
    assert prev['work']=='1'and prev['ok']==prev['permission']=='0'and not a['after']['events']
    assert a['first_decision']==table(before/'trace.csv.regrasp')[0]
    code=(before.parent/'模型'/c).read_text()
    start='    for(int j=at;j<count;j++){'
    restart='''    // These are the actual control decisions preceding this restart.
    if(at>0){
        if(shoulder!=at || table[at*COL]!=6.)throw std::runtime_error("missing closed shoulder grip");
        previous_work=at-15;
        registered_turn=at;
        used_arc='''+repr(float(view['shift_deg']))+''';
    }
'''
    code=once(code,start,restart+start)
    code=once(code,'if(at && j==at+21)return;','if(at && j==at+6)return;')
    code=once(code,'after the hand has opened for the second time','after this grip has opened')
    old=read(trial/'manifest.json')
    source=d/'合力输入/来源/C_L01';source.mkdir(exist_ok=True,parents=True);fs={}
    for item in ['start/live.mjb','start/arm.mjb','start/carry.npz','pickup/prefix.json','pickup/depth.npz','harness.json','wire_contact.json','finish/request.json']:
        original=trial/item;assert sha(original)==old[item];fs[item]=original
    fs['finish/trajectory.csv.at_133']=before/'trace.csv.at_133'
    for key,x in fs.items():
        f=source/key;f.parent.mkdir(parents=True,exist_ok=True)
        if not f.exists():f.symlink_to(x.resolve())
        assert f.resolve()==x.resolve()
    reg={k:sha(p)for k,p in fs.items()}
    if not(source/'manifest.json').exists():(source/'manifest.json').write_text(json.dumps(reg,indent=1)+'\n')
    assert read(source/'manifest.json')==reg
    return source,code
def launch(d,v,tag,which):
    assert tag in ('C_L01','TE_L09') and which in ('project','restore')
    scope=v/'合力';scope.mkdir(exist_ok=True,parents=True)
    if tag=='C_L01':
        k=133;root=d/'随环复位/C';before=root/tag
        S,code=legacy(d,v,before,d/'终检版/静置/C/来源'/tag)
    else:
        k=223;root=d/'终检版/对槽同姿/carry';before=root/tag;S=root.parent/'来源'/tag
        code=(root/'模型'/c).read_text()
        r=read(scope/'C_L01_project.json')
        assert r['common_physics']and r['after']['during']['peak_stop_N']>=0.
    doc=read(root/'build.json')
    assert all(sha(root/'模型'/i)==y for i,y in doc['source'].items())
    prev=read(before/'receipt.json');assert prev['build']==sha(root/'build.json')and not prev['scored']
    snap=sha(before/f'trace.csv.at_{k}')
    assert sha(S/f'finish/trajectory.csv.at_{k}')==snap
    dst=d/'合力输入'/which/tag.split('_')[0];m=dst/'模型'
    assert shutil.disk_usage(d).free>311*2**30 and not (dst/tag).exists()
    text=(root/'模型'/g).read_text()
    source=(d/'随环复位/C/模型'/g).read_text()
    if tag=='TE_L09':assert sha(root/'模型'/g)==sha(d/'终检版/对槽同姿/carry/模型'/g)
    if which=='project':text=project(source)
    logic={c:code,g:text}
    changed=sorted(k for k,s in logic.items()if s!=(root/'模型'/k).read_text())
    if not m.exists():
        shutil.copytree(root/'模型',m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
        for key in changed:
            p=m/key;p.write_text(logic[key])
            doc['source'][key]=doc['changes'][key]=sha(p)
        doc.update(forward=sha(Path(__file__)),pre_commands=sha(root/'build.json'),diagnostic_only=True,innovation=which)
        (dst/'build.json').write_text(json.dumps(doc,indent=1,ensure_ascii=False)+'\n')
    a=read(dst/'build.json')
    assert a['forward']==sha(Path(__file__)) and all(sha(m/k)==u for k,u in a['source'].items())
    assert all((m/k).read_text()==s for k,s in logic.items())
    assert sorted(k for k,u in a['source'].items()if read(root/'build.json')['source'].get(k)!=u)==changed
    if which=='project'and tag=='TE_L09':assert sha(m/g)==sha(d/'合力输入/project/C/模型'/g)
    prereg=dict(tag=tag,from_grip=k,end=k+5,from_tray=False,scored=False,method=which,
        source=sha(before/'receipt.json'),earlier_roll=sha(before/'trace.csv.clock')if k==133 else None,
        comparison=sha(v/('随环/同起点回握.json'if k==133 else '对槽/同姿方案.json')),state=snap,
        program=sha(Path(__file__)),guard=sha(m/g),control=sha(dst/'build.json'),changes=changed,
        basis='angular velocity is already scaled at 21.4 N. Allocate the residual radial component within the previous holding and closing references.',
        unchanged_min_seconds=1.3 if k==133 else 0.,registered=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        criterion='retained feed after opening must increase, no higher maximum from this stroke, no new flange, trip, hand-cable, or unsupported permission. Report both votes.')
    out=scope/(tag+'_'+which+'_登记.json')
    if not out.exists():out.write_text(json.dumps(prereg,indent=1)+'\n')
    else:assert read(out)==dict(prereg,registered=read(out)['registered'])
    os.chdir(m);run(m,S,dst/tag,k)
    f=ctypes.CDLL(None).fflush;f.argtypes=[ctypes.c_void_p];f.restype=ctypes.c_int
    if f(None):raise OSError('flush')
    print(table(dst/tag/'trace.csv.regrasp'))
if __name__=='__main__':
    assert __debug__;launch(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3],sys.argv[4])
