"""Compare two late drives from the same launch checkpoint. Verify the
link back to an independently started trajectory via a closed overlap.
No segment is ever added to the count of assembled articles."""
from 重握传力核查 import *
from 起点与独立整程 import controller_difference

def orbital_comparison(v):
    t='C_L11';records=[]
    for mode in ('grip_timing','tangent_equal'):
        name=f'同抓/forward_budget/{mode}/C_L11_223_243'
        data=section('P70',name)
        reg=read(D/'P70'/name/'登记.json')
        d=D/'P70'/name/'记录'
        origin=reg['signals']['finish/trajectory.csv.at_223']
        assert read(d/'receipt.json')['source']==origin
        doc=read(O/'P70'/(name+'.json'))
        assert data['case']==t and not data['alerts'] and doc['held3'] and not doc['fixture']
        evidence=read(O/'P70/分段余量'/('同抓-forward_budget-'+mode+'-C_L11_223_243.json'))
        assert evidence['evidence']==sha(d.parent/'登记.json')
        assert evidence['lower_mm']>0.
        tail=pilot('P70',d/'thread.f64',18)[-23040:]
        force=pilot('P70',d/'2.f64',22)[-23040:]
        assert (tail[:,13]==128).all()and(tail[:,9:11]>0.).all()and not force[:,[7,13,19,9,15,21]].any()
        term=doc['transfer'][-1]
        assert int(term['challenge_n'])==600 and float(term['actual_work_J'])>float(term['required_J'])
        records.append(dict(activation=origin,pilot=data,max_N=doc['peak'],mean100_N=doc['mean100'],hold_min_N=float(tail[:,10].min()),
           min_teeth_N=float(tail[:,9].min()),work_margin_mJ=1000.*(float(term['actual_work_J'])-float(term['required_J'])),
           screening_mm=evidence['lower_mm']))
    a,b=records
    assert a['activation']==b['activation']
    raw=compare(a['pilot'],b['pilot'],False)
    original=O/'P75/记录'/t/'同段核对-223-488.json'
    full=read(original)
    assert full['equal'] and full['same_action_summaries'] and full['pilot']==a['pilot']['report']
    assert not controller_difference(spec(v),spec('P70')['assembly'],b['pilot']['code'])
    assert spec(v)['mode']=='tangent_equal'
    return dict(v=v,t=t,program=spec(v)['root'],scored=False,prior_trajectory=sha(original),
                initial_records=records,difference=raw,code=sha(Path(__file__)))

def earlier():
    rows=[]
    for t,j,k in [('C_L05',178,213),('C_L17',193,228)]:
        name=f'试段/observable_drive/{t}_{j}_{k}'
        a=section('P69',name);r=read(O/'P69'/(name+'.json'));d=D/'P69'/name/'记录'
        assert r['clear3'] and not r['alerts']and not r['fixture_steps']
        ft=pilot('P69',d/'thread.f64',18)[-23040:]
        assert (ft[:,13]==128).all()and (ft[:,9:11]>0.).all()
        rows.append(dict(case=t,earlier_program=a['code']['program'],source=a['report'],
          held3=bool(r['clear3']),peak_N=max(r['peak']),min_stop=float(ft[:,10].min()),
          steps=a['samples'],scored=False))
    return rows
def run(v):
    data=orbital_comparison(v)
    data['other_registrations']=earlier()
    assert all(x['earlier_program']!=spec(v)['assembly']['finish/continuous.cpp']for x in data['other_registrations'])
    write(O/v/'轨道1867换抓.json',data)
    for x in data['initial_records']:
        print(x['pilot']['code']['mode'],x['pilot']['samples'],max(x['max_N']),max(x['mean100_N']),x['hold_min_N'],x['work_margin_mJ'])
    print([r['same']for r in data['difference']['matches'].values()])
if __name__=='__main__':assert __debug__;run(sys.argv[1])
