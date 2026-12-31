"""Challenge the torque measurement on fixed trajectories. Sensor delays
are additional, never negative. No packet from a later phase is moved back.
These are falsification tests on existing samples, not hardware trials."""
from 支点 import *
from 运动测矩 import measure,inputs
from 保护回读 import sample
from 指令与驱动 import raw
import math,numpy as np
def check(u,v,t,final):
    a=u/v/'新策略/联试整程/整程'/t;f=a/'finish'
    fn=lambda k:f/('trajectory.csv.'+k)
    cold=u/v/'冷存'/t/'索引.json'
    def array(k,w):
        y=fn(k)
        return raw(y,w)if y.is_file()else sample(y,cold,'主试/finish/'+y.name,w)
    ticks=array('ticks',29);s=array('sensing',14);g=array('guard',78)
    n=min(len(ticks),len(s),len(g))
    if final:assert len(s)==len(g)==len(ticks)
    s=s[:n];g=g[:n];ticks=ticks[:n]
    x=inputs(ticks,s);assert np.array_equal(g[:,:2],s[:,:2])
    lock={int(v['index']):v for v in table(fn('lock'))};motion=table(fn('regrasp'))
    force={int(y['index']):y for y in table(fn('forces'))}
    ref=read(OUT/'标尺.json')['reference_Nm']
    tests=[(0,0)]+[(l,0)for l in range(1,4)]+[(0,l)for l in range(1,4)]
    result=[]
    for row in motion:
        if not all(row[k]=='1' for k in ('valid','balanced','work')):continue
        j=int(row['turn']);i=int(row['open']);p=lock[j]
        if not final and (i not in force or i>s[-1,1]):continue
        on=s[:,1]==j
        pre=np.flatnonzero(on&(g[:,3]<=3.)&(s[:,2]-float(p['open_N'])>=.5*float(p['thrust_N'])))
        start=g[pre[0],3]if len(pre)else 3.;tare=float(p['open_Nm'])
        windows=[np.flatnonzero(on&(g[:,3]>start)),np.flatnonzero(s[:,1]==j+2)[:600]]
        threshold=ref+3.*math.sqrt(2)*float(p['sigma_Nm']);assert len(windows[1])==600
        variants=[]
        for lagM,lagQ in tests:
            scores=[]
            for trigger,ix in enumerate(windows):
                x0=ix[max(lagM,lagQ):]
                values=measure(s[x0-lagM,3]-tare,x[x0-lagM]-tare,s[x0-lagQ,5],s[x0,10])
                best=values['window']
                tail=None
                if best:
                    h=best['end']
                    tail=float(s[x0[h-11]-lagQ,5]-s[x0[h]-lagQ,5])
                scores.append(dict(stage=j+trigger*2,score=values['peak'],batch=best,tail_deg=tail))
            best=max(scores,key=lambda a:a['score'])
            variants.append(dict(extra_moment_packets=lagM,extra_encoder_packets=lagQ,
                                 passed=best['score']>threshold,**best))
        rho=force[i];guard=min(float(rho['min_stop']),float(rho['min_thread']))>0 and int(rho['hand_contact_steps'])==0
        result.append(dict(turn=j,open=i,threshold=threshold,actual_min_stop_N=float(rho['min_stop']),
            supported=guard,decision=row['release']=='1',meets=sum(int(x['passed'])for x in variants),
            min_Nm=min(x['score']for x in variants),max_Nm=max(x['score']for x in variants),scenarios=variants))
    if final:
        z=read(OUT/'通道复核'/v/(t+'.json'))
        assert z['manifest']==sha(a/'manifest.json')
        for entry,obs in zip(result,z['observed'],strict=True):
            assert obs['turn']==entry['turn']and abs(obs['calculated']['peak']-entry['scenarios'][0]['score'])<1e-8
        proof=dict(method=sha(Path(__file__)),channel=sha(OUT/'通道复核'/v/(t+'.json')),trials=result,
               warning='Only the paired torque gate is recalculated. No trajectories or original scores modified. Position and moment delays are tested separately, up to 3 control packets.')
        write(OUT/'时窗复核'/v/(t+'.json'),proof)
    print(v,t,'grips',len(result),'loaded',[(x['turn'],x['meets'])for x in result if x['supported']],
           'unsupported above gate',[(x['turn'],x['meets'])for x in result if not x['supported']and x['meets']])
    return result
if __name__=='__main__':
    assert __debug__;u=Path(sys.argv[1]);v=sys.argv[2];tags=sys.argv[3:]
    for t in tags or [x['tag']for x in read(BASE.parent/v/'统一登记.json')['cases']]:check(u,v,t,bool(tags))
