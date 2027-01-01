"""Compare bounded, ungraded pressure laws after one common braked state.
No re-use of the independent release verdict or true loads by the controller."""
from 进度 import *
from 接触扇区 import get
def compare(v,t,base,modes):
    parent=D/v/base;reg=parent/'登记.json';origin=parent/'记录'
    lock=read(reg)
    assert not lock['scored']and lock['case']==t
    source=read(O/v/(base+'.json'));assert not source['scored']and source['entry']==lock
    turn=208;j=turn+1
    out=[];shared={}
    for mode in ['original']+modes:
        q=base if mode=='original'else '同抓/'+lock['source_mode']+'+'+lock['candidate']+'/'+mode+f'/{t}_{j}_{turn+5}'
        d=D/v/q/'记录';tag=read(d.parent/'登记.json');ref=O/v/(q+'.json')
        a=read(ref);receipt=read(d/'receipt.json');assert receipt['registration']==sha(d.parent/'登记.json')
        assert not tag['scored']and not a['scored']and a['entry']==tag and not read(d/'run.json')['warnings']
        if mode!='original':
            assert tag['locked']==sha(reg)and tag['start']==j and tag['case']==t
            for ext in ('','.ctrl'):
                k=f'finish/trajectory.csv.at_{j}'+ext
                assert tag['signals'][k]==sha(origin/(f'trace.csv.rest_{j}'+ext))
                shared[k]=tag['signals'][k]
        rows=lines(d/'trace.csv.forces');lo=sum(int(e['steps'])for e in rows if 0<=int(e['index'])<=j)
        total=int(next(x['steps']for x in rows if int(x['index'])==turn+2));hi=lo+total
        b=get(v,d/'2.f64',22);p=b[lo:hi]
        assert len(b)==a['steps'] and len(p)==total and total>0
        g=get(v,d/'trace.csv.guard',78);x=g[g[:,1]==turn+2]
        hit=next(y for y in a['grips']if y['index']==turn+2)
        peaks=p[:,[19,13,7]].max(0);assert np.allclose(peaks,hit['hand_peak_N'],atol=1.e-6,rtol=0.)
        force=p[:,[21,15,9]];idx=(force>0.).any(1)
        sample=next(z for z in a['transfer']if int(z['turn'])==turn)
        assert int(sample['challenge_n'])==600
        release=next(u for u in lines(d/'trace.csv.regrasp')if int(u['turn'])==turn)
        assert bool(int(release['release']))==a['open']
        out.append(dict(name=mode,evidence=sha(ref),code=tag['program']['program'],
          prefix=None if mode=='original'else a['prefix'],test_peak_N=peaks.tolist(),
          mean100=hit['hand_100ms_N'],work_J=float(sample['actual_work_J']),required_J=float(sample['required_J']),
          fixture_peak_N=float(force.max()),fixture_steps=int(idx.sum()),fixture_trajectory_steps=a['fixture'],
          triggered=bool((x[:,71]>0).any()),issued=a['open'],held3=a['held3'],vote=release))
    for r in out:print(r['name'],np.round([max(r['test_peak_N']),max(r['mean100']),r['work_J']*1000,r['required_J']*1000,r['fixture_peak_N']],3),r['fixture_steps'],r['triggered'],r['issued'])
    write(O/v/('测功对比-'+t+'.json'),dict(reader=sha(Path(__file__)),origin=sha(reg),scored=False,at=j,inputs=shared,trials=out))
if __name__=='__main__':assert __debug__;compare(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4:])
