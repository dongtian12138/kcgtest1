"""Validate sign-based tactile observability against the independent
ledger after the fact. The physical flags never feed an action.
Use only exactly reproducible contiguous touch windows for analysis.
"""
from 进度 import *
from 封存 import sample
def examine(v,t):
    p,g0,o=paths(v,t);f=p/'finish/trajectory.csv'
    g=sample(v,t,'主试/finish/trajectory.csv.guard',78)
    a0=sample(v,t,'监测/2.f64',22)
    table=lines(Path(str(f)+'.datum'));out=[]
    assert 'quant=.010,noise=.030' in (cmodel(v)/'control/grip_bridge.hpp').read_text()
    marks={int(x['measure']):x for x in lines(Path(str(f)+'.shoulder'))}
    for z in table:
        j=int(z['index'])
        if j not in marks:continue
        last=int(marks[j]['tick']);n=int(z['n']);assert n==60
        q=np.searchsorted(g[:,0],last);a=g[q+1-n:q+1]
        assert len(a)==n and a[-1,0]==last and np.all(a[:,1]==j)
        b=a[:,16:19][:,::-1];measured=b.min(1).mean()
        if abs(measured-float(z['minB_Nm']))>=1.e-8:
            out.append(dict(v=v,t=t,index=j,contiguous=False));continue
        # Inspect each underlying physical step for the same duration,
        # not only the timestamps corresponding to the control packets.
        window=a0[last-32*n:last];assert len(window)==32*n
        normals=window[:,[16,10,4]]
        assert np.all(np.diff(a[:,0])==32)
        counts=[int(np.sum(b.min(1)>x))for x in (-.01,-.005,0.,.005,.01)]
        rec=dict(v=v,t=t,index=j,contiguous=True,step=last,physical_rows=len(window),clock=sha(o/'整程.json'),
            recorder=sha(Path(str(f)+'.datum')),previous_grade=read(o/'整程.json')['original'],
            positive_count=counts[2],joint_count_sweep=counts,nonpositive=n-counts[2],
            all_three_majority=bool(2*counts[2]>n),min_moment_Nm=measured,
            mean_F123_Nm=b.mean(0).tolist(),mean_force_N=float(z['axial_N']),spread_mm=float(z['spread_mm']),
            supported_steps_F123=(normals>0.).sum(0).tolist(),triple_steps=int((normals>0.).all(1).sum()),
            mean_observed_normal_F123_N=normals.mean(0).tolist())
        print(t,j,counts,rec['supported_steps_F123'],np.round(normals.mean(0),3))
        out.append(rec)
    return out
if __name__=='__main__':
    rows=[]
    for v,t in [('P64','C_L01'),('P62','C_L03'),('P64','C_L05'),('P65','C_L09'),('P62','C_L13'),('P66','C_L17')]:
        rows+=examine(v,t)
    write(O/'视觉落指/触测符号.json',dict(reader=sha(Path(__file__)),diagnostic=True,unit='Nm',thresholds=[-.01,-.005,0.,.005,.01],
        target='all pads positive in a majority of 60 packets',order=['F1','F2','F3'],rows=rows))
