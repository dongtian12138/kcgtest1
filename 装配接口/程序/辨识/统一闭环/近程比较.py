"""Compare a shared physical approach distance, never equal action counts.
The contact force is measured from the start of the finish clock only."""
from 支点 import *
import math
def run(v):
    home=BASE.parent/v;ref=read(home/'实参.json');pairs=[]
    for a in ref['data']:
        key=a['name']+'.json'
        inputs=[z/'同深度'/key for z in (BASE,home)]
        previous,current=[read(x)for x in inputs]
        assert current['control']==previous['control']==a['controller']
        assert previous['source']==current['source']==sha(Q/'共同进给.py')
        assert current['record']==a['input'] and current['request']==a['plan']['raw']
        assert current['scored']==previous['scored']==False
        assert abs(previous['first_depth_mm']-current['first_depth_mm'])<1.e-7
        a0={x['depth_mm']:x for x in previous['intervals']}
        segments=[]
        for x in current['intervals']:
            limit=x['depth_mm']
            if limit not in a0:continue
            s=a0[limit]
            segments.append(dict(depth_mm=limit,seconds=[s['seconds'],x['seconds']],
                max_N=[max(s['max_N']),max(x['max_N'])],max_100ms_N=[max(s['average_100ms_peak_N']),max(x['average_100ms_peak_N'])],
                fixture_samples=[s['flange_samples'],x['flange_samples']]))
        pairs.append(dict(case=a['name'],records=[sha(k)for k in inputs],common=segments))
    write(home/'同深度对照.json',dict(software=sha(Path(__file__)),versions=['V10',v],comparisons=pairs,
        scope='From physical handoff to first threshold crossing. Not a success test. Ignore differences in connector-only force if loaded on flange.'))
    for q in pairs:
        x=next((j for j in q['common']if j['depth_mm']==12.),None)
        if x:print(q['case'],'to 12',*[round(y,3) for y in x['seconds']+x['max_N']])
if __name__=='__main__':assert __debug__;run(sys.argv[1])
