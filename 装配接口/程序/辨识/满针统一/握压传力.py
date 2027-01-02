"""Absolute ring motion, palm motion and pressure-weighted sliding.
Frictional travel is measured only on non-mixed ring contacts. Falling
off a facet is reported separately from sliding on a loaded facet."""
from 进度 import *
from 起扣复现 import pilot
from 腕功与滑移 import motion,mj
from 封存 import reference_rows,sample
from 短段复用 import unpack
import io

def contact(v,f):
    if f.exists():return raw(f,30,4)
    item=read(D/v/'试段存储/清单.json')[f.relative_to(D/v).as_posix()]
    stream=io.BytesIO();unpack(item,stream)
    return np.frombuffer(stream.getbuffer(),'<f4').reshape(-1,30)

def load_check(v,mode,name):
    p0=O/v/'握压对照'/mode/(name+'.json')
    trial=read(p0);t=trial['t'];j=trial['j']
    p,g,o=paths(v,t);d=D/v/'试段'/mode/name/'记录'
    reg=read(d.parent/'登记.json')
    assert not trial['scored'] and reg['inputs']['start/live.mjb']==sha(p/'start/live.mjb')
    assert sha(O/v/'试段'/mode/(name+'.json'))==trial['test']
    start=reg['pre_steps'];m=mj.MjModel.from_binary_path(str(p/'start/live.mjb'))
    ref=lines(p/'finish/trajectory.csv.forces')
    k0=round(float(ref[0]['t0'])*1920.)
    n=trial['original']['steps'];assert start>0
    pose=reference_rows(v,t,p/'finish/trajectory.csv.poses',31,start-1,start+n)
    force=reference_rows(v,t,g/'2.f64',22,start,start+n)
    c=sample(v,t,'主试/digits.f32.contact',30,'<f4')
    assert len(c)-k0==sum(int(a['steps'])for a in ref if int(a['index'])>=0)
    result={}
    for k in ['original','changed']:
        a=trial[k];n=a['steps']
        if k=='original':
            x,y,z=pose,force,c[k0+start:k0+start+n]
            zref=z
        else:
            x=np.vstack([pose[0],pilot(v,d/'trace.csv.poses',31)[:n]])
            y=pilot(v,d/'2.f64',22)[:n]
            z=contact(v,d/'digits.f32.contact')[:n]
            common=trial['paired_until']
            assert np.array_equal(y[:common],force[:common])and np.array_equal(z[:common],zref[:common])
        b=motion(m,x,y,z)
        assert np.max(np.abs(np.subtract(b['peak_N'],a['peak_N'])))<1.e-8
        assert abs(np.degrees(x[-1,30]-x[1,30])-a['turn_deg'])<1.e-8
        count=(y[:,[17,11,5]]>0.).sum(axis=1)
        assert int((count<3).sum())==a['under_three'] and int((count<2).sum())==a['under_two']
        b['digits_ms']=(np.bincount(count,minlength=4)/7.68).tolist()
        b['three_fraction']=float((count==3).mean())
        b['share_pressure_rows']=[x/n for x in b['single_part_rows']]
        b['contact_digest']=hashlib.sha256(memoryview(z)).hexdigest()
        result[k]=b
        print(t,j,k,'hand / ring / rel / delta',np.round([b[h]for h in ('hand_deg','ring_deg','relative_deg','hand_ring_deg')],3),
           'arc',np.round(b['pressure_weighted_mm'],3),'contact_ms',np.round(b['digits_ms'],2),'mixed',b['mixture_rows'])
    write(O/v/'握压传力'/mode/(name+'.json'),dict(v=v,t=t,j=j,scored=False,paired=sha(p0),measurement=sha(Path(__file__)),
          template=sha(HERE/'腕功与滑移.py'),data=result))
if __name__=='__main__':assert __debug__;load_check(*sys.argv[1:])
