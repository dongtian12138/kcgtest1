"""Preselect one identical challenge type per task, without cherry-picking
opening quality. Each experiment starts at the grip whose V10 execution
first touched the seat. Goals and score are not observed by the controller."""
from 支点 import *
from 策略 import policy
from 整程入口 import TAGS
import datetime
def select(U,method):
    trials=[]
    for tag in TAGS:
        root=U/'统一闭环/来源'/tag
        ready=BASE/'地面/开手逐次'/(tag+'.json')
        impact=read(ready)['first_contact']
        src=read(root/'manifest.json')
        T=[int(x['index'])for x in table(root/'finish/trajectory.csv.forces') if int(x['act'])==6 and int(x['index'])<=impact]
        j=max(T);assert j<=impact<=j+5
        trials.append(dict(tag=tag,begin=j,end=min(483,j+2*15+5),previous_first=impact,proof=sha(ready),
            state=src['finish/trajectory.csv.at_'+str(j)]))
    output=OUT/'短段预选'/(method+'.json')
    job=dict(controller={k:hashlib.sha256(s.encode()).hexdigest()for k,s in policy(U,method).items()},
        driver=sha(HERE/'短段.py'),reference=sha(OUT/'标尺.json'),trials=trials,
        protocol='Start at the recorded V10 motion enclosing the first stop load. At most three attempts, then stop. If permission is issued, require full withdrawal and every one of the 23,040 hold steps. Do not combine outcomes with any other window or a complete trial.',
        open_stage_only=True,scores=False,method=method)
    if not output.exists():write(output,dict(job,registered=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    else:
        previous=read(output);previous.pop('registered');assert previous==job
    return trials
if __name__=='__main__':
    for t in select(Path(sys.argv[1]),sys.argv[2]):print(t['tag'],t['begin'],t['end'])
