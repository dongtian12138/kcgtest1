"""Compare the whole tail of a *single* ungraded pressure candidate
with the parent after the same checkpoint. Derive only diagnostics. If
two solver invocations are needed, verify the redundant post-turn steps,
all six motion streams and the original scene, controller and hand state."""
from 进度 import *
from 起扣复现 import pilot
from 封存 import reference_rows
from 试段 import control
from 起点与独立整程 import controller_difference
from 临界复算 import sources

def digest(a):return hashlib.sha256(memoryview(a)).hexdigest()
def metrics(a,h,phase):
    assert len(a)==len(h)==sum(int(r['steps'])for r in phase if int(r['index'])>=0)
    assert np.max(abs(np.diff(a[:,0])-1./7680.))<1.e-8
    assert np.isfinite(a).all()and np.isfinite(h).all()
    x=a[:,[19,13,7]];n=a[:,[16,10,4]];p=a[:,[18,12,6]]
    y=np.cumsum(np.vstack([np.zeros((1,3)),x]),axis=0)
    avg=(y[768:]-y[:-768])/768.
    hold=int(phase[-1]['index'])==-1 and int(phase[-1]['steps'])==23040
    turns=[r for r in phase if r['act']=='6']
    out=dict(steps=len(a),seconds=len(a)/7680.,force=digest(a),thread=digest(h),ring_relative_deg=sum(
         math.degrees(float(r['spin1'])-float(r['spin0']))for r in turns),
         turns=[int(r['index'])for r in turns],fixture_steps=int((a[:,[21,15,9]]>0).any(1).sum()),
         no_ring_steps=sum(int(r['no_ring'])for r in turns),max_one_steps=sum(int(r['under_two'])for r in turns),
         first_mm=float(phase[0]['depth0']),end_mm=float(h[-1,16]),end_stop_N=float(h[-1,10]),
         peak_N=x.max(0).tolist(),peak100_N=avg.max(0).tolist(),over30_ms=((x>30).sum(0)/7.68).tolist(),
         normal_N=n.max(0).tolist(),contact_peak_N=p.max(0).tolist(),last_action=int(phase[-1]['index']))
    if hold:
        m=h[-23040:];b=n[-23040:]
        out['hold']=dict(samples=len(m),tooth_N=float(m[:,9].min()),stop_N=float(m[:,10].min()),
          pairs_min=int(m[:,13].min()),seal_N=float(m[:,14].min()),contact_steps=int((b>0).any(1).sum()))
    return out

def audit(v,t,mode,start,stop,next_grip=None,through=None):
    p,g,o=paths(v,t);home=O/v
    base=Path('试段')/mode/f'{t}_{start}_{stop}';src=D/v/base/'记录'
    proof=(home/base).with_suffix('.json');test=read(proof);reg=read(src.parent/'登记.json')
    assert not reg['scored'] and not reg['from_tray'] and not test['score']
    assert test['plan']==reg and test['inputs']==sha(src.parent/'登记.json')
    assert test['inputs']==read(src/'receipt.json')['registration']
    assert reg['case']==t and reg['parent']==v and reg['program']['program']==hashlib.sha256(control(v,mode).encode()).hexdigest()
    assert set(controller_difference(spec(v),spec(v)['assembly'],reg['program']))=={'finish/continuous.cpp'}
    seal=read(p/'manifest.json')
    for key,h in reg['inputs'].items():
        assert h==sha(p/key)
    station='finish/trajectory.csv.at_'+str(start)
    assert reg['inputs'][station]==seal[station] and reg['pre_steps']>0
    ledger=lines(p/'finish/trajectory.csv.forces')
    early=lines(p/'finish/trajectory.csv.shoulder')
    assert early
    begin=sum(int(r['steps'])for r in ledger if 0<=int(r['index'])<start)
    assert reg['pre_steps']==begin
    readings=lines(src/'trace.csv.forces');alerts=test['alerts']
    entry=readings;cut=None;link={};traces={}
    if next_grip is not None:
        linked=Path('接续试段')/mode/f'{t}_{next_grip+1}_{through}'
        target=D/v/linked/'记录';note=(home/linked).with_suffix('.json')
        meta=read(target.parent/'登记.json');part=read(note)
        assert meta['assembly']==reg['program'] and meta['source']==sha(proof)
        assert part['registration']==sha(target.parent/'登记.json') and not part['scored'] and not meta['scored']
        assert meta['trial']==t and meta['activation']==next_grip+1 and meta['limit']==through
        for ext in ('','.ctrl'):
            rel='finish/trajectory.csv.at_'+str(next_grip+1)+ext
            assert meta['inputs'][rel]==sha(src/('trace.csv.rest_'+str(next_grip+1)+ext))
        new=lines(target/'trace.csv.forces')
        assert int(new[0]['index'])==next_grip+1 and int(readings[-1]['index'])==stop
        cut=meta['prefix']
        previous=[r for r in readings if 0<=int(r['index'])<=next_grip]
        assert cut==sum(int(r['steps'])for r in previous)
        entry=previous+new;alerts=alerts+part['alerts']
        link=dict(source=sha(note),at=next_grip+1,length=part['streams']['2.f64']['prefix'],streams={})
    for key,w,freq in sources:
        old=pilot(v,src/key,w)
        assert digest(old)==test['streams'][key]['sha']
        if cut is not None:
            new_rows=pilot(v,target/key,w)
            data=part['streams'][key];assert digest(new_rows)==data['sha']
            z=cut if freq==1 else int(np.searchsorted(old[:,0],new_rows[0,0]))
            assert len(old)-z==data['prefix']>0 and np.array_equal(old[z:].view('u8'),new_rows[:len(old)-z].view('u8'))
            link['streams'][key]=data['prefix']
        if key in ('2.f64','thread.f64'):
            traces[key]=old if cut is None else np.concatenate([old[:cut],new_rows])
    alt=metrics(traces['2.f64'],traces['thread.f64'],entry)
    limit=alt['last_action']
    reference=[r for r in ledger if int(r['index'])>=start and (limit<0 or int(r['index'])<=limit) or
        int(r['index'])<0 and limit<0]
    end=begin+sum(int(r['steps'])for r in reference if int(r['index'])>=0)
    a=reference_rows(v,t,g/'2.f64',22,begin,end);h=reference_rows(v,t,p/'finish/m2_steps.f64',18,begin,end)
    main=metrics(a,h,reference)
    assert main['first_mm']==alt['first_mm']
    common=test['streams']['2.f64']['common']
    assert common>0 and np.array_equal(a[:common],traces['2.f64'][:common])
    record=dict(v=v,t=t,mode=mode,scored=False,from_tray=False,driver=reg['program']['program'],
        pilot=sha(proof),controller=spec(v)['root'],earliest_flat=int(early[0]['measure'])+3,begin=start,
        same_force_steps=common,state=seal[station],link=link,original=main,alternative=alt,alerts=alerts,code=sha(Path(__file__)))
    name=f'{t}_{start}_{stop}'+(f'_{through}'if through is not None else '')
    write(home/'握压段比较'/mode/(name+'.json'),record)
    for k in (main,alt):print(t,k['turns'],k['steps'],np.round(k['peak_N'],2),np.round(k['peak100_N'],2),round(sum(k['over30_ms']),2),round(k['end_mm'],5),k.get('hold'))
    print('early',record['earliest_flat'],'start',start,'matched',link.get('length'),'alerts',len(alerts))
if __name__=='__main__':assert __debug__;audit(*sys.argv[1:4],*map(int,sys.argv[4:]))
