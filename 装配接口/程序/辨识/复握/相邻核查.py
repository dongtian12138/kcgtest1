"""Independent replay association for two consecutive real grips. The
first grip is shared with the one-grip brake diagnostic. No release
claim, permit or unmeasured angle is transferred to the second grasp."""
from pathlib import Path
import sys,math,json
import numpy as np
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 同姿量测 import same
from 回握复核 import exposures
from 合力核验 import evaluate,table,sha,read,records
from 整段复核 import latch
def inspect(d,v):
    g=v/'合力';file=g/'相邻登记.json';plan=read(file);tag=plan['case']
    assert plan['version']==sha(here/'相邻再握.py')and plan['prefix']==sha(g/'回落对照.json')
    assert not plan['scored']and plan['one_additional']
    old=d/'承载回落/C'/tag;p=d/'相邻再握/C'/tag
    assert sha(old/'receipt.json')==plan['previous']and sha(p.parent/'build.json')==plan['control']==read(p/'receipt.json')['build']
    assert sha(p/'trace.csv.at_133')==plan['starting']==sha(old/'trace.csv.at_133')
    shared=same(old,p)
    for name,item in shared.items():
        assert (old/name).stat().st_size==item['common']*item['width']*8
    assert records(old,139)==records(p,139)==shared['2.f64']['common']
    photos=exposures(p.parent/'模型',d/'合力输入/来源'/tag,p)
    first=read(g/'回落对照.json')
    H={u['frame']:u for u in photos}
    for x in first['angles']['captures']:
        assert x['image_sha']==H[x['frame']]['image_sha']
    q=table(p/'trace.csv.regrasp');im=list(map(json.loads,(p/'camera/optics.jsonl').read_text().splitlines()))
    assert q[0]==first['actual']['gate'] and q[0]['views']=='0' and q[0]['release']=='0'
    assert im[0]['read']==138 and not im[0]['compatible']and len(im[0]['evidence']['readings'])==2
    assert all(x['status']=='gap'and x['minimum_mm']>x['margin_mm']for x in im[0]['evidence']['readings'].values())
    assert all(t['release']=='0'for t in q)and all(t['prior_work']=='0'for t in table(p/'trace.csv.pair')[1:])
    x=table(p/'trace.csv.clock');reserved=False;second=None;complete=False;met=False
    if x:
        u,=x
        assert int(u['old'])==133 and int(u['opening'])==H[267]['code']and int(u['closing'])==H[278]['code']
        rel=.5*(H[278]['code']-H[267]['code'])
        initial=math.degrees(float(u['window_rad'])-float(u['old_roll_rad']))
        shift=(initial+rel)%45
        reserved=float(u['shift_deg'])>0.
        if reserved:
            assert math.remainder(rel,45.)>.5 and float(u['available'])>=17.5
            assert abs(shift-float(u['shift_deg']))<1.e-10
    if len(q)>1:
        assert len(q)==2 and q[-1]['open']=='153'and q[-1]['repeat']=='0'
        second=evaluate(p,148);complete=True
    z=latch(p,139)if records(p,154)>records(old,139)else None
    if second and z:
        progress=z['stages'][-1]['depth_mm']-first['actual']['final_mm']
        end=second['final_mm'];cap=max(z['peak_finger_F123_N'])
        met=bool(reserved and progress>0. and cap<=max(first['actual']['during']['peak_finger_F123_N'])
            and not z['flange_steps'] and not z['cable_contact_bytes'] and not table(p/'trace.csv.events'))
    else:progress=None;cap=None
    out=dict(code=sha(Path(__file__)),record=sha(file),previous=sha(g/'回落对照.json'),trial=sha(p/'receipt.json'),scored=False,
         registered=reserved,full_additional_window=complete,met_position_comparison=met,shared=shared,
         initial_end_mm=first['actual']['final_mm'],retained_including_opening_mm=progress,maximum_from_open_N=cap,
         state=read(p/'run.json'),frequency_hz=7680,turns=q,evidence=im,observer=photos,alignment=x,all_following=z,second=second,
         alarms=table(p/'trace.csv.events'),fallback=table(p/'trace.csv.decay'),instructions=sha(p/'trace.csv.follow'))
    (g/'相邻回握.json').write_text(json.dumps(out,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    print('common',shared['2.f64']['common'],'shift',x,'opened',progress,'peak',cap,'valid',met)
    if second:print('main',second['retained_mm'],'force',second['during']['peak_finger_F123_N'],'gate',second['gate'])
if __name__=='__main__':assert __debug__;inspect(*[Path(p).resolve()for p in sys.argv[1:3]])
