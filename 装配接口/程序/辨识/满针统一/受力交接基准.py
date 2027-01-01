"""Causal checks across controller revisions. For the upper estimate of
the trigger, a guard record contains the result of update() for this
packet. The next servo call sees that result, also when no packet arrives.
Include every sample to avoid losing a peak between sensing frames."""
from 进度 import *
from 起扣复现 import pilot
from 试段 import control
from 起点与独立整程 import controller_difference
def audit():
    v='P74';w='P75'
    drivers=['tangent_equal','resultant_share']
    data=[]
    for k,j in [('同抓/bearing_transfer/interval_grip/C_L15_268_268',268),
                ('同抓/bearing_transfer+observable_drive/interval_grip/C_L15_283_303',283),
                ('同抓/bearing_transfer+observable_drive/interval_grip/C_L15_283_303',298)]:
        p=D/v/k;d=p/'记录';reg=read(p/'登记.json')
        z=read((O/v/k).with_suffix('.json'))
        assert reg==z['entry']and not z['scored']and not reg['scored']
        assert z['receipt']==sha(d/'receipt.json') and reg['program']['mode']=='interval_grip'
        a=pilot(v,d/'trace.csv.guard',78);q=a[a[:,1]==j]
        assert len(q)>0 and (q[:,2]==6).all()and np.all(np.diff(q[:,0])==32.)
        # A necessary condition, not a report that a command was changed.
        mean=q[:,58:61].mean(1);idx=np.flatnonzero(mean>26.2)
        if j!=298:assert not len(idx)
        else:assert q[idx[0],3]>3.25
        data.append(dict(j=j,folder=k,program=reg['program']['program'],source=sha(p/'登记.json'),
             input_hash=hashlib.sha256(q.tobytes()).hexdigest(),packets=len(q),
             maximum_estimated_mean_N=float(mean.max()),threshold_N=26.2,
             first_possible_s=float(q[idx[0],3]) if len(idx) else None,
             first_step=int(q[0,0]),reached_window=bool(len(idx))))
    builds=[]
    for name in drivers:
        q=D/v/'短测库'/name;z=D/w/'短测库'/name
        if not(z/'build.json').is_file():continue
        assembly=read(q/'build.json');same=read(z/'build.json')
        changes=controller_difference(spec(w),spec(v)['assembly'],assembly)
        assert set(changes)=={'finish/continuous.cpp'}
        assert assembly['program']==same['program']==hashlib.sha256(control(v,name).encode()).hexdigest()
        assert assembly['bounded']==same['bounded']==sha(q/'slice.cpp')==sha(z/'slice.cpp')
        hashes={}
        for tag in ('.text','.rodata','.nv_fatbin'):
            def obtain(lib):
                a=sp.check_output(['objcopy','--dump-section',tag+'=/dev/stdout',lib,'/dev/null'])
                assert len(a)>1000
                return hashlib.sha256(a).hexdigest()
            a=obtain(q/'slice.so');b=obtain(z/'slice.so')
            assert a==b;hashes[tag]=a
        builds.append(dict(mode=name,a=assembly,b=same,shared=hashes))
    write(O/'P75/分担条件核对.json',dict(scored=False,source=sha(Path(__file__)),
        earlier='interval_grip',prior_turns=data,candidate_builds=builds))
    print('prior maxima',[round(x['maximum_estimated_mean_N'],4)for x in data],'compiled',[d['mode']for d in builds])
if __name__=='__main__':assert __debug__;audit()
