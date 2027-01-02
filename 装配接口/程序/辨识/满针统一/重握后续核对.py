"""Audit a measured post-trip recovery and all overlapping signals.
The first input is a full trial's saved closed-grip state, so this is
never a trial result, even when the short withdrawal itself passed."""
from 进度 import *
from 起扣复现 import pilot
from 临界复算 import sources
from 控制身份 import identity
from 持握 import change_pinch
from 试段 import control
from 握压段比较 import metrics
def check(v,t,branch='fresh_support',parent='fresh_rim',first=193,limit=243):
    start=first+15;stop=start+5
    home=O/v;whole=read(home/'记录'/t/'整程.json')
    changed=home/'重握位置'/parent/(t+'.json')
    probe=read(changed)
    a=Path('试段')/parent/f'{t}_{first}_{stop}'
    b=Path('同抓')/parent/branch/f'{t}_{start}_{stop}'
    c=Path('接续试段')/branch/f'{t}_{start+1}_{limit}'
    evidence=[]
    for k in (a,b,c):
        x=D/v/k;f=(home/k).with_suffix('.json')
        run=x/'记录'
        doc=read(f);reg=read(x/'登记.json')
        assert not reg['scored'] and not read(run/'run.json')['warnings']
        if k==a:
            assert doc['plan']==reg and not doc['score']and probe['test']==sha(f)
        elif k==b:
            assert reg==doc['entry']and doc['receipt']==sha(run/'receipt.json')and not doc['scored']
            assert reg['signals']['finish/trajectory.csv.at_'+str(start)]==sha(D/v/a/'记录'/f'trace.csv.at_{start}')
            assert doc['prefix']>=32
        else:
            assert doc['registration']==sha(x/'登记.json') and not doc['scored']
            assert reg['source']==sha((home/b).with_suffix('.json'))
            assert reg['assembly']==evidence[1]['program']
        s=home/'分段余量'/('-'.join(k.parts)+'.json')
        assert read(s)['trace']==sha(f)and not read(s)['formal']
        evidence.append(dict(source=f.relative_to(home).as_posix(),record=sha(f),start=sha(x/'登记.json'),
            screen=sha(s),lower_mm=read(s)['lower_mm'],program=reg.get('program',reg.get('assembly'))))
    # B and C restore a single candidate. Earlier A provides only the
    # position at B. A and B have the same steering code, but the latter
    # uses a different load target on retry. No grade is spliced.
    program=evidence[1]['program'];key='control/load_guard.hpp'
    assert evidence[0]['program']['program']==program['program']==hashlib.sha256(control(v,branch).encode()).hexdigest()
    original=(cmodel(v)/key).read_text()
    assert program['regulator']==hashlib.sha256(change_pinch(branch,original).encode()).hexdigest()
    assert original==change_pinch(parent,original)
    early=D/v/b/'记录';late=D/v/c/'记录';q=read((home/c).with_suffix('.json'))
    meta=read(late.parent/'登记.json')
    for suffix in ('','.ctrl'):
        name=str(start+1)+suffix
        assert meta['inputs']['finish/trajectory.csv.at_'+name]==sha(early/('trace.csv.rest_'+name))
    prefix=meta['prefix'];merged={};pairs={}
    for file,w,step in sources:
        s0=pilot(v,early/file,w);s1=pilot(v,late/file,w)
        assert q['streams'][file]['sha']==hashlib.sha256(memoryview(s1)).hexdigest()
        mark=prefix if step==1 else int(np.searchsorted(s0[:,0],s1[0,0]))
        n=len(s0)-mark
        assert n==q['streams'][file]['prefix']>0 and np.array_equal(s0[mark:].view('u8'),s1[:n].view('u8'))
        pairs[file]=n
        if file in ('2.f64','thread.f64'):merged[file]=np.concatenate((s0[:mark],s1))
    arcs=lines(early/'trace.csv.forces');turns=[e for e in arcs if int(e['index'])==start]
    assert len(turns)==1 and int(turns[0]['steps'])==prefix
    used=turns+lines(late/'trace.csv.forces')
    m=metrics(merged['2.f64'],merged['thread.f64'],used)
    assert m['steps']==prefix+q['streams']['2.f64']['total']
    yes=[r for r in q['votes']if int(r['release'])]
    tail=m.get('hold')
    held=bool(tail and len(yes)==1 and tail['samples']==23040 and tail['pairs_min']==128 and
        min(tail['tooth_N'],tail['stop_N'],tail['seal_N'])>0. and tail['contact_steps']==0 and not m['fixture_steps'])
    assert held==q['retained']
    later=[e for e in lines(early/'trace.csv.events')if int(e['index'])==start and int(e['event'])>0]
    later.extend(e for e in q['alerts']if int(e['event'])>0)
    proof=lines(late/'trace.csv.qualification')
    clearance=min(x['lower_mm'] for x in evidence[1:])
    item=dict(v=v,t=t,controller=identity(v,program),from_tray=False,scored=False,
        code=sha(Path(__file__)),source=sha(changed),baseline=whole['original'],evidence=evidence,overlap=pairs,
        initial_alert=probe['trigger'],reset=probe['reset'],after_alerts=later,
        stage=m,first_grip=start,approval=yes,proof=proof,minimum_lower_after_close_mm=clearance,held3=held)
    write(home/'重握接续'/branch/(t+'.json'),item)
    print(t,'trips',len(later),'held',held,'lower',round(clearance,6),np.round(m['peak_N'],3),np.round(m['peak100_N'],3),tail)
if __name__=='__main__':assert __debug__;check(*sys.argv[1:])
