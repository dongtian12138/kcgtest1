"""Observed ring support during all native act-6 actions. No threshold
or criterion changes. Positive ring normal, never total finger force,
defines a load-bearing tip. We do not impute load between samples."""
from 进度 import *
from 封存 import sample

def runs(mask):
    v=np.flatnonzero(np.diff(mask.astype('i1'),prepend=0,append=0)).reshape(-1,2)
    lengths=v[:,1]-v[:,0]
    assert int(mask.sum())==int(lengths.sum())
    return dict(episodes=len(v),total=int(lengths.sum()),longest=int(lengths.max(initial=0)))

def inspect(v,t):
    p,g,o=paths(v,t)
    lock=read(o/'登记.json');result=read(o/'整程.json')
    assert lock['from_tray'] and lock['program']==spec(v)['root']
    assert result['record']==sha(p/'result.json')
    tab=p/'finish/trajectory.csv.forces'
    assert sha(tab)==read(p/'manifest.json')['finish/trajectory.csv.forces']
    f=sample(v,t,'监测/2.f64',22)
    physical=hashlib.sha256(memoryview(f)).hexdigest()
    assert physical==read(o/'指力口径.json')['channels']['finish']['digest']
    assert len(f)==result['steps_7680'] and abs(f[:,1]*7680.-1.).max()<1.e-8
    n=0;phases=[]
    for r in lines(tab):
        if int(r['index'])<0:continue
        span=int(r['steps']);a=f[n:n+span];n+=span
        if int(r['act'])!=6:continue
        fingers=a[:,[17,11,5]]
        number=(fingers>0.).sum(1)
        yes=np.bincount(number,minlength=4)
        assert int(yes[0])==int(r['no_ring'])
        assert int(sum(yes[:2]))==int(r['under_two'])
        assert int(sum(yes[:3]))==int(r['under_three'])
        # Distinguish single-tip or unloaded intervals from intervals
        # with at least one supporting finger on another part of the plug.
        body=a[:,[16,10,4]]-fingers
        global_count=(a[:,[16,10,4]]>0.).sum(1)
        peak=a[:,[19,13,7]]
        j,h=map(int,np.unravel_index(np.argmax(peak),peak.shape))
        phases.append(dict(index=int(r['index']),start=n-span,steps=span,counts=map_array(yes),
          zero=runs(number<1),max_one=runs(number<2),max_two=runs(number<3),
          max_one_including_other_parts=runs(global_count<2),at_peak_count=int(number[j]),
          peak_N=float(peak[j,h]),peak_finger=h+1,
          under_three_peak_N=float(peak[number<3].max(initial=0)),
          under_two_peak_N=float(peak[number<2].max(initial=0)),
          positive_by_digit=map_array((fingers>0.).sum(axis=0)),
          mixed_steps=int(np.count_nonzero(((body>0.)&(fingers>0.)).any(1)))))
    assert n==len(f) and phases
    s=sum(x['steps'] for x in phases)
    ref=read(p/'result.json')['motion']
    count=map_array(np.sum([x['counts']for x in phases],0))
    assert sum(count)==s and count[0]==ref['no_ring_during_rotation_steps']
    assert sum(count[:2])==ref['only_one_or_fewer_steps']
    out=dict(v=v,t=t,program=lock['program'],physical=physical,phases=sha(tab),reader=sha(Path(__file__)),
        scored=False,grade=sha(o/'整程.json'),basis='ring_normal_positive_native_act_6',hz=7680,
        three_pct=100.*count[3]/s,steps=s,steps_by_finger_count=count,peak_step_contacts=max(phases,key=lambda x:x['peak_N'])['at_peak_count'],
        peak_when_at_most_one_N=max(x['under_two_peak_N']for x in phases),
        peak_when_at_most_two_N=max(x['under_three_peak_N']for x in phases),actions=phases)
    for key in ['zero','max_one','max_two','max_one_including_other_parts']:
        out[key]={x:func(row[key][x]for row in phases) for x,func in [('episodes',sum),('total',sum),('longest',max)]}
    write(o/'旋进承载复核.json',out)
    print(t,s,count,round(out['three_pct'],3),'longest <=1',out['max_one']['longest'],'under 3 peak',round(out['peak_when_at_most_two_N'],2),'n at peak',out['peak_step_contacts'],flush=True)
def map_array(q):return list(map(int,q))
if __name__=='__main__':
    assert __debug__
    for tag in sys.argv[2:]:inspect(sys.argv[1],tag)
