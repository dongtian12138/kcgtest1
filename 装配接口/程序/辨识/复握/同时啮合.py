"""Can all three pads deliver positive geometric moment against eight sectors?
Test the actual four-bar link positions near a right-angle spread. Capture
both zero side force and a relaxed upper envelope. No controller queries
the realized angle. All samples come from already logged physical states.
"""
import sys,numpy as np,json,math,csv
from pathlib import Path
from 承载位置 import table,read,sha
from 落点筛选 import Geometry,I
from 接触锥复核 import checked_solver
def scan(root,out,key):
    if key=='C':name='C_L01';folder='片段';j=133;h=0.
    elif key=='TE':name='TE_L09';folder='复位/TE';j=223;h=-6.5
    else:raise ValueError(key)
    src=root/'新策略/终检版'/folder/name
    t=root/'记录'/name
    assert sha(t/'start/live.mjb')==read(t/'manifest.json')['start/live.mjb']
    idx=sum(int(q['steps'])for q in table(src/'trace.csv.forces')if 0<=int(q['index'])<j)
    assert idx>0
    q=np.fromfile(src/'trace.csv.poses','<f8',count=31,offset=(idx-1)*248)[1:]
    g=Geometry(t,q);solver=checked_solver()
    target=out/'掌形';target.mkdir(exist_ok=True,parents=True)
    path=target/(name+'.csv');all_rows=[];results=[]
    # The first finger and the third finger share the spread actuator.
    # Do not treat alignment of their centreline as contact alignment.
    for palm in (60.,80.,85.,88.,89.5):
        g.arm(h);rows=[]
        for phase in np.arange(0.,45.,.75):
            c,status=g.finger(palm,float(phase))
            a=dict(spread=palm,phase=phase,status=status);rows.append(a)
            if not c:continue
            v=[]
            for i in range(3):
                dot=[float(N@T/np.linalg.norm(T))for f,_,N,mu,Q,S,T,_,z in c if f==2-i]
                a[f'best_F{i+1}']=max(dot);v.append(max(dot))
            a['weakest']=min(v)
            for key1,limit,balance in [('full',30.,False),('balanced',30.,True),('manual',15.,True)]:
                u=solver(c,g.axis,limit,credit=.004045319046628558,balance=balance)
                if not u:continue
                a[key1]=u['corrected_bound_Nm']
                a[key1+'_pure_component']=u['ring_Nm'];a[key1+'_axial_N']=u['axial_N']
                a[key1+'_side_N']=math.sqrt(max(0.,u['net_N']**2-u['axial_N']**2))
                a[key1+'_min_force_N']=min(v['resultant_N']for v in u['digits'])
                a[key1+'_max_force_N']=max(v['resultant_N']for v in u['digits'])
                a[key1+'_spread_Nm']=u['shared_spread_Nm']
        all_rows.extend(rows);print(name,palm,len(rows),flush=True)
        info=dict(palm_deg=palm,inputs=len(rows),valid=sum('balanced'in r for r in rows),
          all_positive=sum(r.get('weakest',-1)>1.e-6 for r in rows),both_mobile=sum(min(r.get('best_F1',-1),r.get('best_F3',-1))>1.e-6 for r in rows))
        for kind in ('full','balanced','manual'):
            w=[r[kind]for r in rows if kind in r]
            info[kind]=np.quantile(w,[.1,.5,.9,1.]).tolist()if w else []
        print(info,flush=True);results.append(info)
    with path.open('w')as f:
        tab=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in all_rows for k in r)),lineterminator='\n')
        tab.writeheader();tab.writerows(all_rows)
    result=dict(case=name,archive=sha(src/'trace.csv.poses'),turn=j,first=idx,source_mjb=sha(t/'start/live.mjb'),grid=sha(path),displacement_mm=h,
       script=sha(Path(__file__)),profiles=results,quantiles=[.1,.5,.9,1.],equivalent_axial_m=.004045319046628558,scored=False,
       limits='upper envelopes at sampled, statically reclosed poses only')
    path.with_suffix('.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    assert __debug__;scan(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
