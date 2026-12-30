"""Compare fresh trials of one input without splicing phases. Preserve
both primary grades. A trial may legitimately have an earlier endpoint."""
from pathlib import Path
import sys,hashlib,json,math,os
from 整程前后对照 import read,sha,table,record_if_ready,paired
def compare(d,v,tag):
    prior=d/'终检版';current=d/'静置整程'
    a,b=[root/'整程'/tag for root in (prior,current)]
    ev=v/'静置验证'
    docs=[x/'地面/整程'/(tag+'.json')for x in [v,ev]]
    x,y=map(read,docs)
    for case,doc in [(a,x),(b,y)]:
        assert doc['receipt']['trial_result']==sha(case/'result.json')and doc['native_ok']
        assert doc['level_data']['from_tray']and not doc['part_of_registered_L_score']
    assert x['model']==y['model']and x['evaluator']==y['evaluator']
    assert x['case']==y['case'] and x['mission']!=y['mission']
    for key in ['harness.json','wire_contact.json','start/live.mjb','pickup/depth.npz','start/carry.npz']:
        assert sha(a/key)==sha(b/key),key
    no_code=lambda case:{k:r for k,r in read(case/'input.json').items()if k!='source'}
    assert no_code(a)==no_code(b)
    first=record_if_ready(a,v/'地面/逐抓载荷');new=record_if_ready(b,ev/'地面/逐抓载荷')
    anchor=prior/'静置'/tag.split('_')[0]/tag
    verify=read(anchor/'receipt.json');assert verify['build']==sha(current/'A/build.json')
    if y['hold']:
        info=paired(b,anchor)
        print('reproduction after real motion',tag,info['all_equal'],info['steps'])
    else:info=None
    items=[]
    for u in first:
        for w in new:
            if u['action']==w['action']:
                items.append(dict(stage=u['action'],first=u,updated=w))
    data=dict(tag=tag,documents=[sha(t)for t in docs],case=x['case'],matched_environment=True,from_tray=True,
        programme=sha(Path(__file__)),different_end=x['grade']!=y['grade'],full_outcomes=[x['grade'],y['grade']],
        witness=info,stages=items,peak_N=[x['forces']['峰N'],y['forces']['峰N']],over30_s=[x['forces']['任一超30秒'],y['forces']['任一超30秒']],
        common_grasps_only=True,older_steps=x['steps'],newer_steps=y['steps'])
    target=ev/'同来料';target.mkdir(parents=True,exist_ok=True)
    (target/(tag+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
    print(tag,len(items),data['peak_N'],data['over30_s'])
if __name__=='__main__':
    assert __debug__;compare(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3])
