"""Read-only replay of the two existing torque windows at packet rate.
The comparison locates prospective changes, without assigning an outcome
to a counterfactual branch. History after divergence is descriptive only."""
from 进度 import *
from 封存 import sample
from 轴系短段 import buffer
from 交接后段预检 import loc

def windows(folder,readings,guard,taps,prefix):
    def running(x,n):
        return np.r_[np.zeros(n-1),np.convolve(x,np.ones(n)/n,'valid')]
    def first(ok):
        k=np.flatnonzero(ok)
        return int(k[0]) if len(k)else None
    controls=lines(folder/(prefix+'.qualification'))
    loaded=lines(folder/(prefix+'.preload'))
    found=[]
    for ref in controls:
        j=int(ref['turn']);n=int(ref['approach_n'])
        sel=readings[:,1]==j
        if n<24 or not np.any(sel):continue
        row=next(r for r in loaded if int(r['turn'])==j)
        x=readings[sel];z=guard[guard[:,1]==j]
        assert len(x)>n and np.array_equal(x[:,0],z[:,0])
        r=x[-n:];z=z[-n:]
        bias=x[-24:,3].mean()-float(row['loaded_Nm'])
        y=x[:,3]-bias
        now=(y[1:]+10.8*np.diff(y))[-n:]
        cmd=-r[:,10];roll=-r[:,5]
        moving=np.r_[np.zeros(23,dtype=bool),np.minimum(cmd[23:]-cmd[:-23],roll[23:]-roll[:-23])>=.20-1.e-8]
        original=np.where(moving,running(now,12),running(y[-n:],12))
        crest=original.max()
        assert abs(crest-float(ref['approach_peak_Nm']))<1.e-8,(j,crest,ref['approach_peak_Nm'])
        target=float(ref['required_Nm']);six=running(now,6)
        alarm=z[:,58:61].max(axis=1)
        fast=first(six>target);standard=first(original>target)
        def rec(at):
            if at is None:return None
            return dict(remaining_packets=n-at-1,step=int(r[at,0]),q6_Nm=float(six[at]),q12_Nm=float(original[at]),
                         max_sensor_risk_N=float(alarm[at]),rolling=bool(moving[at]))
        signals=dict(j=j,active=n,six=rec(fast),twelve=rec(standard),target_Nm=target,
             actual_peak_Nm=float(crest),initial_warning=rec(first(alarm>30.)),hold_window_Nm=float(ref['pulse_peak_Nm']),
             passed_original=bool(int(ref['current'])),maximum_measured_N=float(alarm.max()),fast6_Nm=float(six.max()),
             earlier_ms=None if fast is None or standard is None else (standard-fast)*1000./240.,
             original_end=int(r[-1,0]))
        found.append(signals)
    return dict(windows=found,forces=sha(folder/(prefix+'.preload')),turns=sha(folder/(prefix+'.qualification')),
           reading=hashlib.sha256(readings).hexdigest(),guard=hashlib.sha256(guard).hexdigest(),
           tripped=[{'j':int(x['index']),'step':int(x['step'])}for x in taps if int(x['event'])>0])

def check(v):
    data={}
    for f in sorted((O/v/'记录').glob('C_???/整程.json')):
        t=f.parent.name;p,g,o=paths(v,t);r=read(f)
        y=sample(v,t,'主试/finish/trajectory.csv.sensing',14)
        u=sample(v,t,'主试/finish/trajectory.csv.guard',78)
        marks=lines(p/'finish/trajectory.csv.events')
        saved=windows(p/'finish',y,u,marks,'trajectory.csv')
        manifest=read(p/'manifest.json')
        assert saved['reading']==manifest['finish/trajectory.csv.sensing']and saved['guard']==manifest['finish/trajectory.csv.guard']
        data[t]=dict(record=sha(f),native=r['original'],**saved)
    out=O/v/'制动窗口复算.json'
    if v=='P76':
        top,doc=loc('C_L10',178,213)
        d=buffer(top)
        y=raw(d/'trace.csv.sensing',14)
        u=raw(d/'trace.csv.guard',78)
        saved=windows(d,y,u,lines(d/'trace.csv.events'),'trace.csv')
        data['late_alignment']=dict(record=sha(doc),native=None,**saved)
    for t,x in data.items():
        print(t,[(r['j'],None if r['earlier_ms']is None else round(r['earlier_ms'],2),round(r['six']['max_sensor_risk_N'],2) if r['six']else 0.,round(r['hold_window_Nm'],3))for r in x['windows']if r['six']or r['twelve']])
    write(out,dict(v=v,cases=data,scored=False,source=sha(Path(__file__)),sample_hz=240))
if __name__=='__main__':assert __debug__;check(sys.argv[1])
