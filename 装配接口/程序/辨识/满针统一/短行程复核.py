"""Compare closed loop from identical state after tactile registration.
This analysis consumes two raw experiments at their own time scales. The
only alignment is the first physical step. There is no stitched grade."""
from 重握传力核查 import *
from 起点与独立整程 import controller_difference
from 试段 import control
def scan(v,branch,j):
    root=D/v/branch;d=root/'记录'
    summary=section(v,branch)
    row,=[x for x in summary['orders']if x['j']==j]
    inp=read(root/'登记.json')
    keys=inp['signals']if 'signals'in inp else inp['inputs']
    poses=pilot(v,d/'trace.csv.guard',78)
    turn=poses[poses[:,1]==j]
    assert len(turn)>=24 and np.all(turn[:,2]==6)
    s=pilot(v,d/'trace.csv.sensing',14)
    s=s[s[:,1]==j]
    assert np.array_equal(s[:,0],turn[:,0])
    r=lines(d/'trace.csv.forces')
    lo=sum(int(x['steps'])for x in r if 0<=int(x['index'])<j)
    hi=lo+int(next(x['steps']for x in r if int(x['index'])==j))
    raw_force=pilot(v,d/'2.f64',22)[lo:hi]
    measured=pilot(v,d/'thread.f64',18)[lo:hi]
    assert len(raw_force)==len(measured)==hi-lo
    ii=raw_force[:,[19,13,7]]
    peak=ii.max(0)
    assert np.allclose(peak,row['peak_N'],atol=1.e-6,rtol=1.e-6)
    x=np.cumsum(np.vstack((np.zeros(3),ii)),axis=0)
    avg=((x[768:]-x[:-768])/768.).max(0)
    # 载荷.py omits the first instant only to pair each point with
    # its predecessor pose, so also check the unshifted full first row.
    assert np.max(abs(avg-row['avg100_N']))<1.e-5
    at=int(turn[:,77].argmin())
    metric=dict(order=row,program=summary['code']['program'],locked=sha(root/'登记.json'),body_begin=float(measured[0,16]),
       body_end=float(measured[-1,16]),samples=hi-lo,minimum_reference=float(turn[at,77]),ref_at_s=float(turn[at,3]),
       peak_all=peak.tolist(),peak_100=avg.tolist(),peak_risk=turn[:,[60,59,58]].max(0).tolist(),
       packet_count=len(turn),support_at_start=float(turn[0,77]),proof=summary['report'])
    # For the earlier trial j is an internal checkpoint, for its
    # child it must be the first, explicitly registered source file.
    name='finish/trajectory.csv.at_'+str(j)
    if summary['first']==j:
        value=keys[name]
        assert read(d/'receipt.json')['source']==value
    else:
        assert summary['first']<j and name not in keys
        value=sha(d/('trace.csv.at_'+str(j)))
    return summary,metric,value
def switched(a,b):
    # The new squeeze acts on the very first 240 Hz packet. Verify
    # its entire input separately from the newly requested motor output.
    assert a['case']==b['case'] and a['first']<=b['first']<=a['last']
    def directory(z):return D/z['version']/z['source']/'记录'
    x,y=map(directory,[a,b])
    start=sum(int(m['steps']) for m in lines(x/'trace.csv.forces') if 0<=int(m['index'])<b['first'])
    evidence={}
    for name,w,q in sources:
        f=pilot(a['version'],x/name,w);g=pilot(b['version'],y/name,w)
        off=start if q==1 else int(np.searchsorted(f[:,0],g[0,0]))
        r=f[off:];n=diff(r,g)
        if q==1:assert len(f)==a['samples'] and len(g)==b['samples'] and n>=32
        if name=='trace.csv.sensing':assert n>=1
        if name=='trace.csv.guard':
            changes=np.flatnonzero(r[0].view('u8')!=g[0].view('u8')).tolist()
            assert n==0 and changes and min(changes)>=64 and set(changes)<={64,65,66,67,68,69,77}
            evidence['first_change']=dict(step=int(g[0,0]),same_inputs=43,same_estimates=21,
              input_hash=hashlib.sha256(memoryview(g[0,:43])).hexdigest(),output_columns=changes)
        evidence[name]=dict(row_offset=off,identical=n,command_hop=q)
    return evidence

def same():
    v='P74';j=268
    a,x,key=scan(v,'试段/bearing_transfer/C_L15_253_273',j)
    b,y,other=scan(v,'同抓/bearing_transfer/observable_drive/C_L15_268_288',j)
    assert key==other and key==sha(D/v/a['source']/'记录/trace.csv.at_268')
    assert control(v,'observable_drive')==control('P75','observable_drive')
    assert hashlib.sha256(control(v,'observable_drive').encode()).hexdigest()==y['program']
    c=controller_difference(spec('P75'),spec(v)['assembly'],b['code'])
    assert set(c)=={'finish/continuous.cpp'} and not controller_difference(spec('P75'),spec(v)['assembly'],a['code'])
    assert abs(x['body_begin']-y['body_begin'])<1.e-13
    doc=dict(j=j,scored=False,from_tray=False,activation=key,reference=x,candidate=y,
        compare=switched(a,b),reader=sha(Path(__file__)))
    write(O/'P75/短行程同握.json',doc)
    for z in (x,y):
        print(z['order']['j'],round(z['minimum_reference'],4),round(z['order']['body_mm'],6),
              round(z['order']['ring_vs_shell_deg'],5),np.round(z['peak_all'],3),np.round(z['peak_100'],3),
              round(z['order']['max_shoulder_N'],2),len(z['order']['alarms']))
if __name__=='__main__':assert __debug__;same()
