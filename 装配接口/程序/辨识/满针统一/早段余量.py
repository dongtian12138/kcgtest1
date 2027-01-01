"""How the measured height compares with commanded-turn history before
the change of grip. These records cannot establish actual thread motion."""
from 进度 import *
import csv
def run():
    result=[]
    for v,t in [('P69','C_L'+n)for n in ('01','05','09','13','17')]+[('P70','C_L03'),('P70','C_L11'),('P70','C_L19'),('P72','C_L07')]:
        p,_,o=paths(v,t);d=p/'finish';a=read(d/'request.json')
        z=read(o/'登记.json')
        history=lines(d/'trajectory.csv.policy');measure=lines(d/'trajectory.csv.datum')
        drives=lines(d/'trajectory.csv.lock');fail=[]
        for datum in measure:
            j=int(datum['index'])+3;previous=[x for x in history if int(x['index'])<j-3]
            advance=float(datum['advance']);delta=float(datum['delta'])
            if not previous or float(datum['reject'])or not .1<advance<2.*half(v):continue
            h=previous[-1];u=next((k for k in drives if int(k['index'])==j),None)
            if u is None:continue
            lower=float(h['height_feed_mm'])-float(h['height_sd_mm'])
            free=abs(float(u['open_N']))<3.*float(u['sigma_N'])
            assert a['actions'][j][14]==.1 and a['actions'][j][0]==6
            select=free and delta>.1 and advance+.1<lower and a['corridor']['parameters'][0]==1.
            result.append(dict(controller=v,t=t,supply=z['case'],setting=z['lab'],j=j,
                low_unloaded_force=free,observed_mm=advance,change_mm=delta,lower_mm=lower,
                lead_deficit_mm=lower-advance-.1,eligible=select,previously_changed=bool(fail),raw=sha(o/'登记.json')))
            if select:fail.append(j)
    q=O/'P72/高度与角程.json'
    write(q,dict(source=sha(Path(__file__)),offline=True,scored=False,signals=result))
    with q.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]),lineterminator='\n')
        w.writeheader();w.writerows(result)
    print(len(result),[(y['t'],y['j'],y['previously_changed'])for y in result if y['eligible']])
if __name__=='__main__':assert __debug__;run()
