"""Check the earlier centred landing diagnostic on its recorded filtered
measurement only. Apply the same time-resolved mechanics readout. The
alternative allocation is a hypothetical screen, never the actual rule."""
from 支点 import *
from 同参核查 import procedure
from 运动测矩 import measure
import 牵引复算 as study
def filtered(a,x):
    q=a[:,3]-x
    return measure(q,q,a[:,5],a[:,10])
def run(u):
    old='同握反证/G11/centered'
    motion=procedure(study.estimates,restored=filtered)
    for p in sorted((u/'统一闭环'/old).glob('A_L*/记录')):
        if not (p/'receipt.json').is_file():continue
        key=p.parent.name
        target=OUT/'旧测矩'/old/(key+'.json')
        values=motion(p)
        study.support(p,'trace.csv',values,False,target,old)
        y=read(target)
        y.update(adapter=sha(Path(__file__)),actual='filtered 12-packet mean, equal share',candidate='limited share on a logged path only')
        assert all(x['screened']==(x['equal_Nm']>=.55)for x in values)
        write(target,y)
if __name__=='__main__':assert __debug__;run(Path(sys.argv[1]))
