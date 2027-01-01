"""Compare full independent grip integrations with partial pilots.
Check all six numerical streams. Only assess the finished grip. Do not
read a future arm target or extend any acceptance to the whole run.
"""
from 瞬态对照 import *
from 起扣复现 import pilot
from 受力全窗 import worst

def check(v,t,j,last,method,lo,hi):
    r,stamp=address(v,t,j,method,lo,hi)
    branch=read(stamp);sp0=read(r/'登记.json')
    x,d,_=points(v,t,j,last,method)
    spec0=read(x/'登记.json')
    tag=spec0['program']['program']
    assert not spec0['scored'] and not spec0['from_tray']
    assert tag==sp0['candidate']['assembly']['program']
    assert branch['registration']==sha(r/'登记.json')
    assert branch['station']==spec0['inputs'][f'finish/trajectory.csv.at_{j}']
    old,ref=address(v,t,j,'exact',0,(sp0['total']+31)//32*32);prev=read(ref)
    assert prev['exact'] and prev['station']==branch['station']
    times=lines(d/'trace.csv.forces')
    assert times[0]['index']==str(j) and int(times[0]['steps'])==branch['stop']
    n=branch['stop'];samples={}
    for file,cols,stride in sources:
        origin=old/'记录'/file;cut=r/'记录'/file
        q=pilot(v,origin,cols);a=pilot(v,cut,cols)
        assert hashlib.sha256(memoryview(q)).hexdigest()==prev['physical'][file]['test']
        assert hashlib.sha256(memoryview(a)).hexdigest()==branch['physical'][file]['test']
        start=(spec0['pre_steps']+lo)//stride-spec0['pre_steps']//stride
        b=q[:start]
        full=pilot(v,d/file,cols)[:start+len(a)]
        assert np.array_equal(full[:start].view('u8'),b.view('u8')) and np.array_equal(full[start:].view('u8'),a.view('u8')),file
        samples[file]=dict(prior=len(b),resumed=len(a),total=len(full),digest=hashlib.sha256(memoryview(full)).hexdigest())
    z=pilot(v,d/'2.f64',22)[:n]
    y=pilot(v,d/'thread.f64',18)[:n]
    assert len(z)==n==len(y)
    f=z[:,[19,13,7]]
    result=dict(v=v,t=t,index=j,assembled=False,from_tray=False,scored=False,observer=sha(Path(__file__)),controller=tag,
        registration=sha(x/'登记.json'),reference=sha(ref),partial=sha(stamp),streams=samples,steps=n,
        force=f.max(0).tolist(),max_mean_100ms_N=[worst(col,100)[0]for col in f.T],end_depth=y[-1,16],min_pin_pairs=int(y[:,13].min()),
        end_shoulder_N=y[-1,10],spin_deg=np.rad2deg(z[-1,3]-z[0,3]),diagnosis='same active stroke')
    write(O/v/'连续正旋'/f'{t}_{j}_{method}_{last}.json',result)
    print(v,t,method,n,np.round(result['force'],3),round(result['end_depth'],6))

if __name__=='__main__':
    assert __debug__
    for v,t,start,last in [('P55','C_L05',55680,228),('P58','C_L03',49920,243)]:
        if len(sys.argv)<2 or v in sys.argv[1:]:check(v,t,178,last,'monotone_stop',start,182400)
