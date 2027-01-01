"""Verify the two distinct unscored tests without constructing a score.
The older branch is checked to the second closed hand; the successor
has its own complete withdrawal. Match each boundary at physics rate."""
from 进度 import *
from 试段 import control
from 接触扇区 import get
def run():
    v='P73';t='C_L07';tag='C_L07_193_193'
    primary=paths(v,t)[0];root=O/v
    paths0=['试段/retain_room/C_L07_193_213',
        '试段/continuous_feed/'+tag,'同抓/retain_room/short_contact/C_L07_208_228']
    sites=[D/v/k for k in paths0];notes=[root/(k+'.json')for k in paths0]
    receipts=[read(x)for x in notes]
    regs=[read(f/'登记.json')for f in sites]
    for f,r,q,k in zip(sites,receipts,regs,paths0):
        assert not q['scored']and not r['alerts']
        assert q==r.get('plan',r.get('entry'))and read(f/'记录/receipt.json')['registration']==sha(f/'登记.json')
        assert q['program']['program']==hashlib.sha256(control(v,k.split('/')[-2]).encode()).hexdigest()
    f0,f1,f2=[f/'记录'for f in sites]
    assert regs[0]['inputs']==regs[1]['inputs']
    assert regs[1]['program']['program']==spec('P74')['assembly']['finish/continuous.cpp']
    assert sha(primary/'finish/trajectory.csv.at_193')==regs[0]['inputs']['finish/trajectory.csv.at_193']
    assert sha(f0/'trace.csv.at_208')==regs[2]['signals']['finish/trajectory.csv.at_208']
    assert regs[2]['locked']==sha(sites[0]/'登记.json')
    m=read(f2/'run.json');assert not m['warnings']
    after=receipts[2];assert after['held3'] and not after['fixture']
    rates={};n=regs[2]['at']
    for name,width,step in [('2.f64',22,1),('thread.f64',18,1),('trace.csv.guard',78,32),
             ('trace.csv.sensing',14,32),('trace.csv.poses',31,1),('trace.csv.mesh',4,1)]:
        a,b,c=[get(v,f/name,width)for f in (f0,f1,f2)]
        for seq,doc in [(a,receipts[0]),(b,receipts[1])]:assert hashlib.sha256(seq).hexdigest()==doc['streams'][name]['sha']
        assert np.array_equal(a[:len(b)].view('u8'),b.view('u8'))
        assert len(b)<len(a)
        start=n if step==1 else int(np.searchsorted(a[:,0],c[0,0]))
        common=min(len(a)-start,len(c))
        ix=np.flatnonzero((a[start:start+common].view('u8')!=c[:common].view('u8')).any(axis=1))
        shared=int(ix[0])if len(ix)else common
        assert shared>0
        if name=='2.f64':assert shared==after['prefix']
        rates[name]=dict(matched_first=len(b),matched_second=shared,second=hashlib.sha256(c.tobytes()).hexdigest())
    assert rates['2.f64']['matched_first']==86215
    h=get(v,f2/'thread.f64',18);a=get(v,f2/'2.f64',22)
    assert len(h)==len(a)==after['steps']and len(a)>23040
    assert (h[-23040:,9:11]>0).all() and (h[-23040:,13]==128).all() and (h[-23040:,14]>0).all()
    assert not a[-23040:,[7,13,19,4,10,16,9,15,21]].any() and not a[:,[9,15,21]].any()
    row=after['transfer'][-1];assert row['current']=='1'
    assert not(f2/'cable_hand.f64').stat().st_size
    floors=[]
    for k,r in zip((paths0[0],paths0[2]),(notes[0],notes[2])):
        m=read(root/'分段余量'/(k.replace('/','-')+'.json'))
        assert m['eligible_distal_screen'] and m['trace']==sha(r)
        floors.append(m['lower_mm'])
    evidence=dict(graded=False,from_tray=False,version_count=3,source=sha(Path(__file__)),docs=[sha(x)for x in notes],
            programs=[x['program']['program']for x in regs],matches=rates,formal_input=sha(primary/'finish/trajectory.csv.at_193'),
            second_input=sha(f0/'trace.csv.at_208'),minimum_local_bounds_mm=floors,
            stroke193=receipts[1]['turns'][0],last208=dict(peak=after['peak'],mean100=after['mean100'],
                 torque_margin_mNm=1.e3*(float(row['approach_peak_Nm'])-float(row['required_Nm'])),
                 work_margin_mJ=1.e3*(float(row['actual_work_J'])-float(row['required_J'])),
                 final_shoulder_low_N=h[-23040:,10].min(),finish_depth_mm=h[-1,16],steps=len(a)))
    write(root/'再抓测功确认.json',evidence)
    print(evidence['last208'])
if __name__=='__main__':assert __debug__;run()
