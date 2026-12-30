"""Restricted recorded-input decision comparison for the early A05 trial.
No re-simulation, no use of plant state. Reject a branch that would command
a different motion, extra brake packet or earlier shutter. This is not a
general emulator of V4 and is not an independent assembly."""
from pathlib import Path
import hashlib,csv,math,sys,json
here=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def table(p):
    with p.open()as f:return list(csv.DictReader(f))
def derived(q,b,robust):
    # Sufficient restriction for this unambiguous trial. In particular no
    # first-window test with a positive lever but no positive evidence.
    assert q['prior']==q['ambiguous']==q['pressure_test']==q['settle_blocks']=='0'
    assert int(q['condition'])and b['transfer']==b['armed']==b['stable']==b['quiet']==b['observable']=='1'
    assert not int(b['pause'])
    positive=int(b['positive'])==1;work=int(q['above_work'])==1
    lever=float(b['lever_mm']);spread=float(b['spread_mm'])
    assert positive or lever<=spread # no new brake wait
    # Only the negative-lever branch changes eligibility in this record.
    if robust!=bool(int(q['eligible'])):assert not positive and lever<0 and not work
    t=.00762/(2*math.pi*.020)
    ok=robust and (positive or (lever>20*(.45-t)/(1+.45*t) and work))
    weak=bool(int(q['old_vote'])) and not robust
    if weak:raise ValueError('new weak-traction retest would need closed-loop replay')
    request=robust and work and not ok and not int(q['reduce_support'])
    return ok,request,robust and work
def prove(data):
    assert data['program']==sha(Path(__file__)) and data['scored']==data['another_trajectory']==False
    assert data['different_source']==['finish/continuous.cpp'] and data['guard_count']==71058
    prior=-1;pending=-1;request=False;images=[];changed=[]
    for p in data['reviewed']:
        q=p['qualification'];b=p['load'];t=int(q['turn']);vote=p['decision']
        assert p['coast_packets']==60 and p['approach']=='shoulder'
        assert t==int(b['turn'])==int(vote['turn'])==int(p['brake']['turn'])
        assert p['unloading_motion_deg']>0.
        assert abs(float(q['balanced_capacity'])-p['moving'])<1e-9
        assert abs(float(q['total_capacity'])-p['moving_mean'])<1e-9
        assert request==bool(int(q['reduce_support']))
        assert (p['moving']>=.55)==bool(int(q['eligible']))
        for clock in ['moving','rest']:
            x=3*.45*(.001*23.6)*(max(0.,min(p[clock+'_bridge'])-p['band'])/.120)
            assert abs(p[clock]-x)<1.e-12
            ok,req,work=derived(q,b,x>=.55)
            assert ok==bool(int(q['current']))==bool(int(vote['original']))
            assert req==bool(int(q['request_support']))
        if (p['rest']>=.55)!=(p['moving']>=.55):changed.append(t)
        request=req
        previous=prior>=0 and t==prior+15
        shutter=t==pending or (previous and bool(int(q['above_work'])) and bool(int(b['armed'])))
        if shutter:images.append(t+5)
        if previous and not shutter:
            # Even the lowest noise value prevents a shutter here.
            assert float(p['brake']['drive_Nm'])<=.55+3*.005
        assert shutter==(int(vote['views'])in [0,1])
        opposite=pending<0 and previous and ok and work
        assert not opposite
        release=t==pending and work and vote['views']=='1'
        assert (t==pending)==bool(int(vote['repeat'])) and release==bool(int(vote['release']))
        prior=t if work and not ok else -1
        if ok and pending<0:pending=t+15
        assert p['new_support']==req and p['new_qualify']==ok and p['new_release']==release
    assert changed==[133] and images==data['images']==[168] and pending==163 and release
    return changed
def run(d,v):
    import numpy as np
    parent=d/'提前整程';tag='A_L05';trial=parent/'整程'/tag;src=trial/'finish'
    def path(k):return src/('trajectory.csv.'+k)
    def stream(k,n):return np.memmap(path(k),'<f8','r').reshape(-1,n)
    manifest=read(trial/'manifest.json')
    root=v/'提前验证';a=read(root/'地面/整程'/f'{tag}.json')
    assert a['receipt']['trial_manifest']==sha(trial/'manifest.json')
    old,new=[read(d/f/'A/build.json')for f in ('提前整程','静置整程')]
    assert old['source'].keys()==new['source'].keys()
    variants=[k for k in old['source']if old['source'][k]!=new['source'][k]]
    assert variants==['finish/continuous.cpp']
    for b,f in zip([old,new],['提前整程','静置整程']):
        assert all(s==sha(d/f/'A/模型'/k)for k,s in b['source'].items())
    files={}
    for k in ['guard','allocation','ticks','events','qualification','preload','policy','regrasp','reserve','shoulder','forces']:
        f=path(k);files[k]=sha(f)
        assert files[k]==manifest[str(f.relative_to(trial))]
    guard=stream('guard',78);alloc=stream('allocation',24);tick=stream('ticks',29)
    assert np.array_equal(guard[:,0:3],alloc[:,0:3])and np.array_equal(guard[:,16:19],alloc[:,7:10])
    assert np.all(guard[:,70]==0)and np.all(alloc[:,20]==0)
    assert np.array_equal(guard[:,1],tick[:,0]) and np.array_equal(guard[:,64:67],tick[:,26:29])
    assert len(table(path('events')))==0 and np.all(np.isfinite(tick[:,20:]))
    assert all(float(k['command_deg'])>0 for k in table(path('policy')) if k['record']=='turn')
    group=lambda key:{int(k['turn']):k for k in table(path(key))}
    h=group('preload');u=group('qualification');w=group('regrasp');j=group('reserve')
    steps=[int(r['measure'])+3 for r in table(path('shoulder'))]
    assert steps==[103,118,133,148,163]
    assert all(w[t]['original']==w[t]['release']==u[t]['request_support']=='0'for t in w if t<steps[0])
    out=[]
    for t in steps:
        moving=np.flatnonzero(guard[:,1]==t);coast=np.flatnonzero(guard[:,1]==t+1)
        assert np.all(guard[moving,2]==6)and np.all(guard[coast,2]==0)
        assert np.all(np.diff(guard[np.r_[moving,coast],0])==32)and np.all(guard[coast-1,70]==0)
        band=float(alloc[moving[-1],19])
        assert np.all(alloc[np.r_[moving,coast],19]==band)
        assert abs(band-float(h[t]['bridge_band_Nm']))<1e-12
        buffer=[[0.,0.,0.]for _ in range(24)];mean=[0.,0.,0.];cnt=0
        r=dict(qualification=u[t],decision=w[t],load=h[t],brake=j[t],approach='shoulder',
               band=band,turn_packets=len(moving),coast_packets=len(coast),unloading_motion_deg=float(j[t]['arm_roll_deg']))
        for name,idx in [('moving',moving),('rest',coast)]:
            for y in guard[idx,16:19].tolist():
                for k in range(3):mean[k]+=(y[k]-buffer[cnt%24][k])/24.
                buffer[cnt%24]=y;cnt+=1
            r[name]=3*.45*(.001*23.6)*(max(0.,min(mean)-band)/.120)
            r[name+'_mean']=3*.45*.001*23.6*max(0.,sum(mean)/3.-band)/.120
            r[name+'_bridge']=mean.copy()
        ok,req,work=derived(u[t],h[t],r['rest']>=.55)
        r.update(new_support=req,new_qualify=ok,new_release=work and w[t]['repeat']=='1'and w[t]['views']=='1')
        out.append(r)
        print(t,round(r['moving'],6),round(r['rest'],6),ok,req)
    images=[json.loads(x)['read']for x in (trial.parent/(tag+'-meter')/'camera/optics.jsonl').read_text().splitlines()]
    data=dict(case=tag,program=sha(Path(__file__)),record=sha(root/'地面/整程'/f'{tag}.json'),scored=False,
        another_trajectory=False,guard_count=len(guard),images=images,different_source=variants,
        controllers=[b['source'][variants[0]] for b in [old,new]],source=files,reviewed=out)
    print('eligibility changed only',prove(data))
    f=v/'复探前对照';f.mkdir(exist_ok=True)
    (f/(tag+'.json')).write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    assert __debug__
    if len(sys.argv)>1:run(*map(Path,sys.argv[1:]))
    else:
        v=here.parents[2]/'验证/换抓';p=read(v/'复探前对照/A_L05.json')
        assert p['record']==sha(v/'提前验证/地面/整程/A_L05.json')
        print('eligibility changed',prove(p))
