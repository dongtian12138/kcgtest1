"""Verify the complete unscored S5 grip and the late probe, including
the entire post-release observation. Optional fresh-run comparison."""
from 临界复算 import *
def validate(review=False):
    v='P55';s='power_hold';q=O/v;binding=spec(v)
    long=Path('同抓/swivel')/s/'C_L01_193_198'
    tail=Path('临界后段')/s/'begin_71040_lag_0'
    receipt=read((O/'P52'/long).with_suffix('.json'));cut=read((O/'P54'/tail).with_suffix('.json'))
    assert receipt['held3']and not receipt['scored']and not receipt['alerts']and not receipt['fixture']
    assert cut['local_only_verified']and not cut['scored']
    active=receipt['entry']['program']
    assert active['program']==binding['assembly']['finish/continuous.cpp']
    assert active['regulator']==binding['assembly']['control/load_guard.hpp']
    u=D/'P52'/long/'记录';m=D/'P52'/tail/'记录';master=D/'P52/同抓/swivel/shared_duty/C_L01_193_198/记录'
    assert sha(u/'receipt.json')==receipt['receipt']
    records={}
    for f,width,step in sources:
        p=71040//step
        a=raw(u/f,width);b=raw(m/f,width);c=raw(master/f,width)
        assert p>0 and len(a)-p==len(b)
        assert np.array_equal(a[:p].view('u8'),c[:p].view('u8'))
        assert np.array_equal(a[p:].view('u8'),b.view('u8'))
        x=dict(prior=p,after=len(b),total=len(a),prefix_sha=hashlib.sha256(a[:p].tobytes()).hexdigest(),short_sha=sha(m/f),all_sha=sha(u/f))
        assert x['short_sha']==cut['identical'][f]['hash']
        records[f]=x
    assert (u/'cable_hand.f64').stat().st_size==0
    decision=lines(u/'trace.csv.regrasp')[-1];departure=lines(u/'trace.csv.departure')[-1]
    assert departure['observed']=='CLEAR'and int(departure['packets'])==720
    assert all(int(decision[k])==1 for k in ['valid','balanced','work','views','release'])
    qualification=lines(u/'trace.csv.qualification')[-1]
    assert int(qualification['challenge_n'])==600 and float(qualification['actual_work_J'])>float(qualification['required_J'])
    view=json.loads((u/'camera/optics.jsonl').read_text().splitlines()[-1])
    assert view['compatible']and len(view['evidence']['readings'])==2
    h=raw(u/'thread.f64',18);a=raw(u/'2.f64',22)
    first=np.flatnonzero(h[:,10]>0)[0]
    assert (h[first:,10]>0).all()and (h[:,9]>0).all()and (h[:,13]==128).all()
    start=sum(int(x['steps'])for x in lines(u/'trace.csv.forces') if 0<=int(x['index'])<198)
    assert not a[start:,[4,10,16,9,15,21]].any()and len(h)>start+23040
    stamp=q/'末抓闭环.json'
    doc=dict(candidate=v,mode=s,graded=False,from_tray=False,case='C_L01',first_action=193,operator='independent full last grip only',
       full_ref=sha((O/'P52'/long).with_suffix('.json')),partial_ref=sha((O/'P54'/tail).with_suffix('.json')),channels=records,
       peaks=receipt['peak'],peak100=receipt['mean100'],proof=qualification,departure=departure,body_start_mm=h[0,16],
       body_end_mm=h[-1,16],first_shoulder_step=int(first)+1,turn_and_release_steps=len(h),
       shoulder_min3_N=h[-23040:,10].min(),thread_min3_N=h[-23040:,9].min(),pin_min=int(h[:,13].min()),
       code=sha(Path(__file__)),source=active['program'])
    if not review:write(stamp,doc)
    else:
        p,g,o=paths(v,'C_L01')
        assert read(o/'实际装载.json')['fresh']and read(o/'整程.json')['record']==sha(p/'result.json')
        rows=lines(p/'finish/trajectory.csv.forces')
        offset=sum(int(z['steps'])for z in rows if 0<=int(z['index'])<193)
        result={}
        for f,width,step in sources:
            path=g/f if f=='2.f64'else p/'finish'/('m2_steps.f64'if f=='thread.f64'else f.replace('trace','trajectory'))
            rawslice=raw(path,width)[offset//step:]
            result[f]=hashlib.sha256(rawslice.tobytes()).hexdigest()==records[f]['all_sha']
        write(o/'末抓比对.json',dict(offset=offset,vs=sha(stamp),matches=result,only_evaluation=True))
        print(result)
    print('S5',len(h),int(first)+1,'all checked',np.round(doc['peaks'],3),doc['shoulder_min3_N'],doc['pin_min'])
if __name__=='__main__':assert __debug__;validate('fresh'in sys.argv)
