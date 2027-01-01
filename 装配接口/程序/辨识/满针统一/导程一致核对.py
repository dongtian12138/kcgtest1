"""Counterfactuals at identical checkpoints. The only feedback that this
offline report reconstructs is from the prior completed wrist/tactile data.
Never append a restart to a primary experiment or assign a completed score."""
from 进度 import *
from 试段 import points,control
from 接触扇区 import get
from 控制身份 import identity
from 抵肩不复压 import orient
from 压力版本 import check as solver

def profile(v,t,j):
    p,g,o=paths(v,t)
    f=p/'finish'
    readtable=lambda a:lines(f/('trajectory.csv.'+a))
    prior=[a for a in readtable('policy')if int(a['index'])<j][-1]
    curr=[a for a in readtable('lock')if int(a['index'])==j][0]
    memo=[a for a in readtable('datum') if int(a['index'])<j and int(a['success'])][-1]
    a=read(f/'request.json')['actions'][j];assert a[0]==6 and a[2]>0 and a[14]>0
    # This check is scoped to the first forward regrasp, before a reversal.
    assert int(prior['index'])==j-14 and prior['record']=='coast'
    assert sum(r['record']=='turn'and float(r['command_deg'])>0 for r in readtable('policy') if int(r['index'])<j)==1
    H=float(memo['advance']);delta=float(memo['delta'])
    J=float(prior['height_feed_mm']);sd=float(prior['height_sd_mm']);span=max(a[14],sd)
    consistent=delta>a[14]and J-sd>a[14]and abs(H-J)<=span
    offset=float(curr['open_N']);s=float(curr['sigma_N'])
    # Prediction of whether pose alignment would be requested using
    # only the observable fields that are available in this log.
    return dict(key=canonical([prior,curr,memo]),height_mm=H,lead_estimate_mm=J,spread_mm=sd,quant_mm=a[14],
      increment_mm=delta,threshold_mm=span,error_mm=H-J,inside_mm=span-abs(H-J),agree=consistent,
      free_force_N=offset,noise_N=s,within_free_noise=abs(offset)<3*s,original_prior=prior['index'])

def branch(v,t,mode,j,last):
    u,q,file=points(v,t,j,last,mode)
    a=read(file);r=a['plan'];p,g,o=paths(v,t)
    assert not a['score']and not r['from_tray']and not r['scored']
    assert r==read(u/'登记.json')and a['inputs']==sha(u/'登记.json')and r['start']==j and r['end']==last
    assert r['program']['program']==hashlib.sha256(control(v,mode).encode()).hexdigest()
    start=f'finish/trajectory.csv.at_{j}';assert r['inputs'][start]==sha(p/start)
    receipt=read(q/'receipt.json')
    assert not receipt['scored']and receipt['registration']==a['inputs']and not read(q/'run.json')['warnings']
    foo=lines(q/'trace.csv.forces')
    by={int(z['index']):z for z in lines(q/'trace.csv.policy')if z['record']=='turn'}
    assert foo and int(foo[0]['index'])==j and int(foo[-1]['index'])==last
    logs={'2.f64':22,'thread.f64':18,'trace.csv.guard':78,'trace.csv.sensing':14,'trace.csv.poses':31,'trace.csv.mesh':4}
    assert set(logs)==set(a['streams'])
    for k,n in logs.items():
        data=get(v,q/k,n)
        assert hashlib.sha256(data).hexdigest()==a['streams'][k]['sha']
        assert len(data)==a['streams'][k]['rows']
    h=get(v,q/'thread.f64',18)
    b=get(v,q/'2.f64',22);assert len(h)==len(b)==a['count']==sum(int(z['steps'])for z in foo)
    x=b[:,[19,13,7]];av=np.cumsum(np.vstack((np.zeros((1,3)),x)),axis=0)
    assert np.array_equal(x.max(0),a['peak'])
    turns=[]
    for f in foo:
        if int(f['act'])!=6:continue
        i=int(f['index']);r0=by[i]
        turns.append(dict(i=i,move_s=int(f['steps'])/7680,request_deg=float(r0['command_deg']),
             wrist_deg=float(r0['wrist_deg']),spin_deg=math.degrees(float(f['spin1'])-float(f['spin0'])),
             body_feed_mm=float(f['depth1'])-float(f['depth0']),body_end_mm=float(f['depth1'])))
    return dict(source=file.relative_to(O).as_posix(),record_hash=sha(file),mode=mode,stamp=canonical(r['inputs']),
        controller=identity(v,r['program']),solver=solver(spec(v)),version=v,case=t,start=j,end=last,steps=len(x),
        peak_N=x.max(0).tolist(),mean_peak_100ms_N=((av[768:]-av[:-768])/768).max(0).tolist(),
        prior_same_rows={k:s['common']for k,s in a['streams'].items()},
        all_prior_equal=all(s['common']==s['rows'] for s in a['streams'].values()),
        test_key=canonical({k:s['sha']for k,s in a['streams'].items()}),thread_max_N=float(h[:,9].max()),
        min_fixture_rows=int((b[:,[21,15,9]]>0).any(1).sum()),
        guard_events=sum(int(x['event'])>0 for x in a['alerts']),released=bool(a['release']),
        turns=turns,body_net_mm=float(foo[-1]['depth1'])-float(foo[0]['depth0']),body_end_mm=float(foo[-1]['depth1']))
def audit():
    settings=[('P67','C_L19',43,43,['exact','lever_metric','park_axis']),
              ('P67','C_L19',28,28,['park_axis','entry_plane']),
              ('P67','C_L19',28,43,['lead_conflict','feed_witness','supported_tilt']),
              ('P62','C_L03',28,28,['lead_conflict','feed_witness','supported_tilt']),
              ('P68','C_L05',28,28,['lead_conflict','supported_tilt'])]
    p=paths('P67','C_L19')[0]/'finish';rows=[]
    facts={};a1=None
    for v,t,j,l,modes in settings:
        if j==28:facts[t]=profile(v,t,j)
        same=[branch(v,t,m,j,l)for m in modes]
        assert len({i['stamp']for i in same})==1
        if 'exact'in modes:assert same[0]['all_prior_equal']
        for i in same:
            print(v,t,i['mode'],j,l,i['steps'],*[round(e,3)for e in (i['body_net_mm'],i['body_end_mm'],max(i['peak_N']))],i['all_prior_equal'],i['guard_events'])
        rows+=same
    assert orient(control('P67','supported_tilt'))==control('P68','supported_tilt')
    records=[i for i in lines(p/'trajectory.csv.policy')if i['record']=='turn'and int(i['index'])<=223]
    steps=[i for i in lines(p/'trajectory.csv.forces')if int(i['index'])<=223 and int(i['act'])==6]
    assert [i['index'] for i in records]==[i['index'] for i in steps]and int(steps[-1]['index'])==223
    baseline=[dict(op=int(c['index']),requested_deg=float(c['command_deg']),wrist_deg=float(c['wrist_deg']),
            relative_deg=math.degrees(float(f['spin1'])-float(f['spin0'])),depth_mm=float(f['depth1']),time_s=float(f['t1']))
            for c,f in zip(records,steps)]
    code=hashlib.sha256(control('P68','supported_tilt').encode()).hexdigest()
    note=dict(offline_only=True,scored=False,reader=sha(Path(__file__)),candidate=code,prior_digest=canonical([records,steps]),
            registered_original_prefix=baseline,measurements=facts,pilots=rows)
    write(O/'P67/起扣同点对照.json',note)
    for t,v in facts.items():print(t,round(v['error_mm'],4),round(v['threshold_mm'],4),v['agree'],v['within_free_noise'])
if __name__=='__main__':
    assert __debug__;audit()
