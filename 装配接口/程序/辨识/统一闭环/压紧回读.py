"""Audit the kinematic coordination on stored feedback, without restarting
the plant or assigning a score. This is a one-packet intervention.
The previous command is the command that was actually sent."""
from 支点 import *
from 保护回读 import sample
import numpy as np,ctypes as ct,subprocess as sp

def observer(model):
    src=HERE/'压紧回读.cpp'
    with tempfile.TemporaryDirectory() as tmp:
        so=Path(tmp)/'shadow.so'
        sp.run(['g++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared','-I'+str(model/'control'),str(src),'-o',str(so)],check=True)
        f=ct.CDLL(str(so)).before_link
    f.restype=None
    f.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_long,ct.c_void_p]
    return f

def analyze(u,v,t,final):
    plan=read(BASE.parent/v/'统一登记.json')
    assert v=='G11' or plan['charge']=='increment'
    scene=u/v/'新策略/联试整程';model=scene/'A/模型'
    src=model/'finish/continuous.cpp'
    assert sha(src)==plan['controller_delta']['finish/continuous.cpp']
    assert 'tripod::fresh_proof=false;'in src.read_text() and 'tripod::fresh_proof=true;'not in src.read_text()
    trial=scene/'整程'/t;root=trial/'finish'
    loc=root/'trajectory.csv.guard'; marker=root/'trajectory.csv.shoulder'
    cold=u/v/'冷存'/t/'索引.json'
    if final:
        raw=sample(loc,cold,'主试/finish/trajectory.csv.guard',78)
        target=read(trial/'manifest.json')
        assert hashlib.sha256(raw.view('u1')).hexdigest()==target['finish/trajectory.csv.guard']
        assert sha(marker)==target['finish/trajectory.csv.shoulder']
    else:
        raw=np.memmap(loc,'<f8',mode='r',shape=(loc.stat().st_size//624,78))
    assert len(raw)>10 and raw[0,0]==32 and np.all(np.diff(raw[:,0])==32)
    if final:
        steps=sum(int(k['steps'])for k in table(root/'trajectory.csv.forces')if int(k['index'])>=0)
        # Physics continues at 7680 Hz after the last 240 Hz delivery.
        # Require every scheduled packet, including the exact final timestamp.
        assert steps//32==len(raw) and int(raw[-1,0])==steps-steps%32
        assert sha(root/'trajectory.csv.forces')==target['finish/trajectory.csv.forces']
    flat=np.zeros(len(raw),dtype=np.uint8)
    for x in table(marker):
        j=int(x['measure'])+3
        flat[(raw[:,1]>=j-2)&(raw[:,1]<=j+5)]=1
    output=np.empty((len(raw),35),dtype=np.float64)
    observer(model)(raw.ctypes.data,flat.ctypes.data,len(raw),output.ctypes.data)
    error=output-raw[:,43:]
    error[:,21:24]=0.
    maximum=float(abs(error).max())
    assert maximum<2.e-8,(t,maximum,np.unravel_index(abs(error).argmax(),error.shape))
    # Nominal and applied increments are compared on the identical history.
    old=raw[:,19:22]
    nominal=output[:,21:24]-old; actual=raw[:,64:67]-old
    change=nominal-actual
    altered=abs(change)>1.e-10
    assert (nominal[altered]>0).all() and (actual[altered]>=-1.e-12).all()
    assert change.min()>-1.e-10
    eligible=(flat>0)&(raw[:,2]==6.)&(raw[:,70]==0.)&(raw[:,7]==1.)
    assert not altered[~eligible].any()
    active=np.nonzero(altered.any(1))[0]
    # Where two or more digits ask to close, both are scaled by the
    # same factor. A negative increment and every retreat are unchanged.
    pos=nominal>1.e-7
    gain=np.divide(actual,nominal,out=np.zeros_like(actual),where=pos)
    several=pos.sum(1)>=2
    high=np.where(pos,gain,-np.inf).max(1);low=np.where(pos,gain,np.inf).min(1)
    disparity=float((high-low)[several].max(initial=0))
    assert disparity<1.e-7
    def sum3(m):return (1000*m[:,::-1].sum(0)).tolist()
    doc=dict(case=t,program=sha(Path(__file__)),observer=sha(HERE/'压紧回读.cpp'),
        inputs=len(raw),original_untouched=True,reconstructed_max_abs=maximum,
        opportunities=int(eligible.sum()),modified_packets=len(active),
        actions=sorted(int(j) for j in set(raw[active,1])),
        multi_digit_packets=int(np.sum(several[active])),largest_scale_difference=disparity,
        changed_relief=int(((nominal<0)&altered).sum()),changed_guard=int(altered[raw[:,70]!=0].sum()),
        F123_requested_mrad=sum3(np.maximum(0.,nominal[eligible])),
        F123_issued_mrad=sum3(np.maximum(0.,actual[eligible])),
        F123_removed_mrad=sum3(change[eligible]),
        note='One-step comparison at delivered inputs. Sum of positive increments in eligible packets only. Neither a second closed loop nor an estimate of prevented contact force.')
    if v=='G11':
        assert len(active)==0 and abs(change).max()<2.e-9
    elif final:
        doc.update(first_tick=int(raw[0,0]),last_tick=int(raw[-1,0]),tail_steps=steps%32,physical_steps=steps,manifest=sha(trial/'manifest.json'),guard=target['finish/trajectory.csv.guard'],
                   header=sha(model/'control/load_guard.hpp'),wrench=sha(model/'control/wrench.hpp'))
        write(BASE.parent/v/'地面/压紧回读'/(t+'.json'),doc)
    print(t,len(raw),'packets',len(active),'affected on',len(doc['actions']),'turns, retained relief, alarms unchanged, mismatch',maximum)
    return doc
if __name__=='__main__':
    assert __debug__ and sys.argv[4] in ('read','final')
    analyze(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3],sys.argv[4]=='final')
