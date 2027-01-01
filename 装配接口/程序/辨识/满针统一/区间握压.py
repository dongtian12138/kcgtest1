"""Same-activation tests of a lower re-entry pressure. The earlier
comparison is re-run with the actual proposed source, and all three
finger and command streams are checked without creating a new grade."""
from 短行程复核 import *
def run(phase):
    v='P74';case='C_L15'
    s1='同抓/bearing_transfer/observable_drive/C_L15_268_288'
    s2='同抓/bearing_transfer/interval_grip/C_L15_268_268'
    s3='同抓/bearing_transfer+observable_drive/interval_grip/C_L15_283_303'
    assert phase in ('lead','next','both')
    src=control(v,'interval_grip')
    assert src==control('P75','interval_grip')
    motor=hashlib.sha256(src.encode()).hexdigest()
    receipt=read(O/'P75/短行程同握.json')
    assert receipt['candidate']['locked']==sha(D/v/s1/'登记.json')
    data=dict(v=v,source=motor,scored=False,from_tray=False,reader=sha(Path(__file__)))
    if phase in ('lead','both'):
        a,x,state=scan(v,s1,268);b,y,second=scan(v,s2,268)
        assert b['code']['program']==motor and state==second==receipt['activation']
        assert x['samples']==y['samples']==b['samples']
        assert x['order']==y['order']
        prefix=compare(a,b,False)
        for name,d in prefix['matches'].items():assert d['same']==d['new']>0
        print(268,'identical',y['samples'],round(y['order']['body_mm'],6),np.round(y['peak_all'],3))
        data['lead']=dict(source=second,earlier=x,candidate=y,identical=prefix)
    if phase in ('next','both'):
        a,x,state=scan(v,s1,283);b,y,second=scan(v,s3,283)
        assert b['code']['program']==motor and state==second
        assert read(D/v/s3/'登记.json')['locked']==sha(D/v/s1/'登记.json')
        assert x['body_begin']==y['body_begin']
        data['next']=dict(source=state,earlier=x,candidate=y,observations=switched(a,b))
        for z in (x,y):
            print(283,'depth',round(z['body_end'],6),'travel',round(z['order']['body_mm'],6),
              'angle',round(z['order']['ring_vs_shell_deg'],4),np.round(z['peak_all'],2),'protection',len(z['order']['alarms']))
        result=read((O/v/s3).with_suffix('.json'))
        data['next'].update(end=result['result'],protection_events=b['alerts'],local_held3=result['held3'],
                 contact=result['contact'],opening=result['open'],terminal_stop_N=result['stop_N'],force=result['peak'])
    if phase=='both':
        write(O/'P75/同一握压律.json',data)
if __name__=='__main__':assert __debug__;run(sys.argv[1])
