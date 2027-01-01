"""Audit repeated load transfers across separate short ungraded tests.
No motor, controller or full-course assessment consumes these observations."""
from 进度 import *
from 临界复算 import sources
from 起扣复现 import pilot
from 起点与独立整程 import diff

def section(v,k):
    x=D/v/k;d=x/'记录';r=read(x/'登记.json')
    y=(O/v/k).with_suffix('.json');s=read(y)
    assert r['scored'] is False and not r.get('from_tray')
    assert not s.get('score',s.get('scored'))and not read(d/'run.json')['warnings']
    if 'registration'in s:
        assert sha(x/'登记.json')==s['registration']
    else:
        assert s.get('entry',s.get('plan'))==r
        assert read(d/'receipt.json')['registration']==sha(x/'登记.json')
    code=r.get('assembly',r.get('program'))
    assert 'isolated_contact'not in code and 'regulator'not in code
    assert sha(D/v/'短测库'/code['mode']/'slice.so')==code['binary']
    f=lines(d/'trace.csv.forces')
    assert len(f)>0
    phases={int(i['index']):i for i in f if int(i['index'])>=0}
    roll={int(i['index']):i for i in lines(d/'trace.csv.policy') if i['record']=='turn'}
    events=lines(d/'trace.csv.events')
    moves=[]
    for g in s.get('turns',s.get('grips')):
        if g['mode']!=6:continue
        j=g['index'];q=roll[j]
        # The carrier loads in 载荷.py are paired to the preceding
        # pose and therefore omit sample 0 only in the opening action.
        before=sum(int(x['steps'])for i,x in phases.items() if i<j)
        assert g['start']==max(1,before) and g['end']==before+int(phases[j]['steps'])
        a=[e for e in events if int(e['event'])>0 and int(e['index'])==j]
        moves.append(dict(j=j,wrist_deg=float(q['wrist_deg']),command_deg=float(q['command_deg']),
              ring_vs_shell_deg=g['relative_deg'],body_mm=g['advance_mm'],terminal_mm=g['depth_mm'],
              torque100=g['torque100_Nm'],moment_share=g['per'],peak_N=g['hand_peak_N'],avg100_N=g['hand_100ms_N'],
              above30_ms=g['over30_ms'],max_shoulder_N=g['max_stop'],min_pins=g['min_pins'],alarms=a))
    return dict(source=k,case=r.get('case',r.get('trial')),version=v,report=sha(y),ungraded=True,
           code=code,orders=moves,first=min(phases),last=max(phases),samples=sum(int(p['steps'])for p in phases.values()),
           alerts=[a for a in events if int(a['event'])>0],resets=[a for a in events if int(a['event'])<0])

def compare(a,b,complete):
    assert a['case']==b['case'] and a['first']<=b['first']<=a['last']
    def directory(z):return D/z['version']/z['source']/'记录'
    x,y=map(directory,[a,b])
    start=sum(int(m['steps']) for m in lines(x/'trace.csv.forces') if 0<=int(m['index'])<b['first'])
    matches={}
    for name,w,q in sources:
        f=pilot(a['version'],x/name,w);g=pilot(b['version'],y/name,w)
        if q==1:
            assert len(f)==a['samples'] and len(g)==b['samples']
            off=start
        else:off=int(np.searchsorted(f[:,0],g[0,0]))
        r=f[off:];n=diff(r,g)
        if complete:assert len(g)>len(r)==n>0
        assert n>0
        matches[name]=dict(off=off,same=n,old=len(r),new=len(g),common_sha=hashlib.sha256(memoryview(r[:n])).hexdigest())
    return dict(first=b['first'],overlap=complete,earlier=a['report'],later=b['report'],matches=matches)
def audit(option=''):
    v='P74';t='C_L15'
    a,b,c=[section(v,x)for x in ('试段/bearing_transfer/C_L15_253_273','接续试段/bearing_transfer/C_L15_269_303',
        '同抓/bearing_transfer/bearing_transfer/C_L15_298_318')]
    assert a['code']==b['code']==c['code'] and a['code']['program']==spec('P75')['assembly']['finish/continuous.cpp']
    assert all(z['case']==t for z in (a,b,c))
    assert b['orders'][-1]['j']==c['orders'][0]['j']==298
    # The complete physical streams, including the first sample, must
    # match bit-for-bit. The derived pose pairs have unequal endpoints.
    assert [(int(h['index']),int(h['event']))for h in c['alerts']]==[(298,2),(313,2)]
    assert len(c['resets'])==1 and int(c['resets'][0]['index'])==307
    assert all(q['max_shoulder_N']==0 for z in (a,b,c) for q in z['orders'])
    if option:
        assert option.isidentifier()
        d=section(v,'同抓/bearing_transfer/'+option+'/C_L15_269_288')
        out=dict(variant=d,control=b,comparison=compare(b,d,False))
    else:
        out=dict(pilots=[a,b,c],comparisons=[compare(a,b,True),compare(b,c,True)])
    out.update(reader=sha(Path(__file__)),scored=False,controller_input=False,case=t)
    write(O/'P75'/('重握传力'+('-'+option if option else '')+'.json'),out)
    for entry in out.get('pilots',[out.get('variant')]):
        for z in entry['orders']:print(z['j'],round(z['ring_vs_shell_deg'],3),round(z['body_mm'],6),round(max(z['peak_N']),3),len(z['alarms']))
if __name__=='__main__':assert __debug__;audit(*sys.argv[1:])
