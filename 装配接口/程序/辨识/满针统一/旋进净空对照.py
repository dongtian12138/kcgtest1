"""Compare sealed, ungraded pilots with a common loaded state. Verify
the short screen and compute encoder plunge from trace packets only."""
from 进度 import *
from 接触扇区 import get
def check(v,t,methods):
    regs=[];data=[]
    for m in methods:
        s=f'试段/{m}/{t}_178_183';dir=D/v/s;f=O/v/(s+'.json');z=read(f)
        assert not z['score']and not z['plan']['from_tray'] and not z['alerts']
        assert sha(dir/'登记.json')==z['inputs'] and z['plan']==read(dir/'登记.json')
        reg=z['plan']
        assert reg['parent']==v and reg['case']==t and reg['mode']==m
        regs.append((reg['inputs'],reg['pre_steps'],reg['reverse']))
        a,b=[O/v/k/('-'.join(s.split('/'))+'.json')for k in ['正旋近点','分段余量']]
        p=read(a);g=read(b)
        assert p['ledger']==g['evidence']==z['inputs'] and g['trace']==sha(f)
        assert g['samples']==z['count']and p['diagnostic'] and not g['formal']
        assert len(z['streams'])==6
        if m=='exact':
            assert all(x['common']==x['rows']==x['available']for x in z['streams'].values())
        q=get(v,dir/'记录/trace.csv.guard',78)
        assert hashlib.sha256(q).hexdigest()==z['streams']['trace.csv.guard']['sha']
        w=q[q[:,1]==178];d=w[0,27]-w[:,27]-(7.62/(2.*np.pi))*np.maximum(0.,w[0,30]-w[:,30])
        r,=[x for x in z['turns']if x['index']==178]
        assert p['n']==int(lines(dir/'记录/trace.csv.forces')[0]['steps'])
        data.append(dict(program=reg['program']['program'],name=m,report=sha(f),screen=sha(b),cad=sha(a),
           sharedForceSteps=z['streams']['2.f64']['common'],maxExtra=float(np.max(d)),
           time=float(p['n'])/7680,deg=r['relative_deg'],gain=r['advance_mm'],peak=z['peak'],mean100=r['hand_100ms_N'],
           drive_scope=[p['lower_at_closest'],min(p['min_finite_mm'])],
           grouped=g['lower_mm'],sample=g['minimum_sample_mm'],ok=g['eligible_distal_screen']))
    assert regs and all(k==regs[0]for k in regs)
    return dict(scored=False,origin=regs[0],method=sha(Path(__file__)),records=data)
if __name__=='__main__':
    assert __debug__
    v,t,*methods=sys.argv[1:]
    out=check(v,t,methods);write(O/v/('旋进净空-'+t+'.json'),out)
    for z in out['records']:print(z['name'],z['sharedForceSteps'],np.round([z['maxExtra'],z['deg'],z['gain'],max(z['peak']),max(z['mean100']),*z['drive_scope'],z['grouped'],z['sample']],4))
