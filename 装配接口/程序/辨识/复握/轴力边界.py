"""Conditional grasp-only wrench envelopes for a 5 N axial-force interval.
Input is a kinematic closure and the shape-derived friction cone per site.
The relaxed solve can spend lateral force, which must be reported explicitly.
"""
import sys,json,math,csv,inspect,copy
from pathlib import Path
from 承载位置 import sha,table,read
import 落点筛选 as grip
import 接触锥复核 as qc
import numpy as np
def constrained():
    # Add both signs of a single nonnegative cone bound. Do not approximate
    # the circular friction cone. Reapply the residual certificate with the
    # two additional dual components projected on the nonnegative axis.
    a=inspect.getsource(grip.bound)
    b=inspect.getsource(qc.certify)
    assert b.count('pos+8')==3
    b=b.replace('pos+8','pos+10')
    pattern='    if balance:\n'
    assert a.count(pattern)==1
    a=a.replace(pattern,'''    axial=axis@F.sum(axis=0)
    add(np.vstack([axial,-axial]),[5.,5.],cb.NonnegativeConeT(2))
'''+pattern)
    a=a.replace('return -float(s.obj_val_dual)', '''assert abs(float(axial@f))<=5.00001
    return certify(rows,axis,limit,credit,balance,s,B,b,obj,F,D)''')
    env=dict(vars(grip))
    exec(compile(b+'\n'+a,'<force-constrained-cone>','exec'),env)
    return env['bound']
def scan(z,dest,v):
    if v=='TE':tag='TE_L09';phase=223;folder='复位/TE';shift=8.034244954110783
    elif v=='C':tag='C_L01';phase=133;folder='片段';shift=0.
    else:raise ValueError(v)
    case=z/'记录'/tag;p=z/'新策略/终检版'/folder/tag
    reg=table(p/'trace.csv.datum')[-1]
    if v=='TE':shift=float(table(p/'trace.csv.reset')[0]['inward_deg'])
    n=sum(int(f['steps'])for f in table(p/'trace.csv.forces')if 0<=int(f['index'])<phase)
    assert n>0
    state=np.fromfile(p/'trace.csv.poses',dtype='<f8',offset=248*(n-1),count=31)[1:]
    g=grip.Geometry(case,state)
    solver=constrained();free=qc.checked_solver()
    margin=28.-17.5 if v=='TE' else 56.-17.5
    poses=[(60.,26.6),(60.,23.1421),(60.,20.1),(80.,20.1)] if v=='TE'else [(60.,26.6),(88.,26.6)]
    lines=[];reps=[]
    for palm,mm in poses:
        group=[];g.arm(mm-float(reg['operating']))
        for offset in np.arange(0.,margin+.01,.5):
            # Nut rotated oppositely to the hand for relative phase only.
            cells,why=g.finger(palm,shift-offset)
            item=dict(palm=palm,mm=mm,inward=float(offset),status=why);group.append(item)
            if not cells:continue
            for cap in (15.,30.):
                for balance in (True,False):
                    for credit in (0.,.004045319046628558):
                        u=solver(cells,g.axis,cap,credit=credit,balance=balance)
                        if not u:continue
                        w=free(cells,g.axis,cap,credit=credit,balance=balance)
                        if w:assert u['solver_Nm']<=w['corrected_bound_Nm']+1.e-6
                        label=('f'if not balance else 'b')+str(int(cap))+('_assist' if credit else '')
                        item[label]=u['corrected_bound_Nm']
                        item[label+'_amp']=u['axial_N']
                        item[label+'_side']=math.sqrt(max(0.,u['net_N']**2-u['axial_N']**2))
                        item[label+'_minfinger']=min(f['resultant_N']for f in u['digits'])
        report=dict(palm=palm,mm=mm,n=len(group))
        for k in ['b15','f15','b30','f30','b15_assist','f15_assist','b30_assist','f30_assist']:
            a=[q for q in group if k in q]
            if a:
                best=max(a,key=lambda q:q[k])
                report[k]=dict(maximum=best[k],best_shift=best['inward'],side_N=best[k+'_side'],axial_N=best[k+'_amp'],
                    median=float(np.median([q[k]for q in a])),valid=len(a),minfinger=best[k+'_minfinger'])
        lines.extend(group);reps.append(report)
        print(tag,palm,mm,[(k,round(report[k]['maximum'],3),round(report[k]['side_N'],1))for k in ('f15','b30','f30')if k in report],flush=True)
    dest=dest/'定轴力';dest.mkdir(exist_ok=True,parents=True);name=dest/(tag+'.csv')
    with name.open('w')as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in lines for k in r)),lineterminator='\n')
        writer.writeheader();writer.writerows(lines)
    report=dict(trial=tag,action=phase,pose_index=n-1,source=sha(p/'trace.csv.poses'),program=sha(Path(__file__)),contact=sha(Path(grip.__file__)),
        solver=sha(Path(qc.__file__)),summary=reps,grid=sha(name),limit_axial_N=5.,equivalent_arm_m=.004045319046628558)
    name.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    assert __debug__;scan(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
