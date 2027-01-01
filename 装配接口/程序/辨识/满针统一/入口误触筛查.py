"""Replay the off-axis condition at *every* eligible grip in the
available calibration set. This is an offline necessary-condition
test on trajectories of preceding versions. No grading or live input.
Also evaluate the observed change in timing under bounded input offsets."""
from 进度 import *
from 封存 import reference_rows
from 早期阻转筛查 import evaluate
from 试段 import control
def replay(source):
    t=source['trial'];v=source['source'];p,_,o=paths(v,t);d=p/'finish'
    assert source['registration']==sha(o/'登记.json')
    z=lines(d/'trajectory.csv.forces');stage=[];n=0;ends={}
    ct=read(d/'request.json')['actions']
    for r in z:
        j=int(r['index'])
        if j<0:continue
        n+=int(r['steps']);ends[j]=n//32
    if not 13 in ends:ends[13]=read(o/'求解中止.json')['load_count']//32
    for r in lines(d/'trajectory.csv.datum'):
        j=int(r['index'])+(4 if int(r['attempt'])==1 else 3)
        if j not in ends or not int(r['success']) or j>=len(ct) or ct[j][0]!=6:continue
        if float(r['advance'])>=1.05 or float(r['advance'])>ct[j][14]or ct[j][2]<=0:continue
        assert ct[j][3]==3.
        stage.append(j)
    s=reference_rows(v,t,d/'trajectory.csv.guard',78,0,max(ends[j]for j in stage))
    rows=[]
    for j in stage:
        zero=np.flatnonzero((s[:,5]>0)&(s[:,1]<j));assert len(zero)
        sign=s[zero[-1],1];z=int(np.flatnonzero(s[:,1]==sign)[0])
        a=s[z:ends[j]].copy();assert len(a)>0 and int(a[-1,1])==j
        # Use the same equations while selecting the current action.
        if j!=13:
            assert not (a[:,1]==13).any()
            a[a[:,1]==j,1]=13
        y=evaluate(a)
        if j==13:assert y['step']==source['step']and y['possible']==source['possible']
        readings=a[a[:,1]==13]
        exposed=[]
        for gap in (-.15,0.,.15):
            for roll in (-15.,0.,15.):
                b=a.copy()
                # Test biases relative to the final unloaded window. Add
                # constant error at the packet input, filtered exactly.
                lag=1.-(.045/(.045+1./240.))**np.arange(1,len(readings)+1)
                b[b[:,1]==13,33]+=gap*lag
                b[b[:,1]==13,36]+=roll*lag
                test=evaluate(b)
                if test['possible']:exposed.append(dict(force=gap,moment=roll,step=test['step']))
        rows.append(dict(stroke=j,motion=y,checks=9,events=exposed))
    return dict(t=t,v=v,trace=sha(d/'trajectory.csv.datum'),events=rows)
def run():
    base=O/'P73/初握十组.json'
    table=[]
    for a in read(base)['records']:
        y=replay(a);table.append(y)
        print(y['t'],[(r['stroke'],r['motion']['possible'],round(r['motion']['peak_6packet_Nmm'],1),len(r['events'])) for r in y['events']],flush=True)
    ident=hashlib.sha256(control('P73','guided_feed').encode()).hexdigest()
    write(O/'P73/偏载离线扫描.json',dict(controller=ident,stage='prior signals only',reader=sha(Path(__file__)),
          inputs=sha(base),sources=table,graded=False))
if __name__=='__main__':assert __debug__;run()
