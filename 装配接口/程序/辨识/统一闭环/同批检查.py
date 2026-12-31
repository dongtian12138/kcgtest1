"""Offline checks for the preselected recovery and stop observations.
This report cannot authorize a motion. Short and whole episodes are kept
separate even when their controller code is byte-identical."""
from 支点 import *
import math
from 末段预选 import select
from 短段核对 import assess
from 观测重算 import pilot
from 末段判读 import receipt
def check_finished(U,method):
    tests=select(U,method);done=[];complete=True
    area=OUT/'短段'/method;reg=OUT/'短段预选'/(method+'.json');plan=read(reg)
    for t in tests:
        label='{tag}_{begin}_{end}'.format(**t);doc=area/(label+'.json')
        if not doc.is_file():complete=False;print('pending',label);continue
        assess(U,method,label)
        q=read(doc);r=read(OUT/'短段核对'/method/doc.name);ev=q['stamp']
        assert ev['driver']==plan['driver']and ev['proposal']==plan['controller']
        assert ev['tag']==t['tag'] and ev['at']==t['begin']and ev['last']==t['end']and ev['station']==t['state']
        assert ev['utc']>=plan['registered'] and not r['score']and ev['source']==sha(U/'统一闭环/来源'/t['tag']/'manifest.json')
        decisions=receipt(q['signals'],r['probes']);h=decisions['permitted']
        if h:
            observed=next(a for a in r['probes']['data']if a['turn']==h['turn'])
            assert observed['opening']==h['open']
            print('observed before permission',h['turn'],observed['stop_N'],observed['thread_N'],observed['hand_steps'])
        y=dict(case=t['tag'],episode=label,evidence=sha(doc),status=sha(OUT/'短段核对'/method/doc.name),motion=r['program'],
               contact_event=bool(h and observed['stop_N']>0 and observed['thread_N']>0 and observed['hand_steps']==0),
               terminal=r['terminal_observed'],alarms=r['triggers'],check=h,
               peak=r['max_N'],mean100=r['mean100_N'],substeps=r['steps'],hold=r['hold'])
        done.append(y)
    pilot(U,method)
    for row in done:
        x=OUT/'短段视野'/method/(row['episode']+'.json')
        assert read(x)['source']==row['status']
        row.update(orientation=sha(x))
    good=complete and len({d['motion']for d in done})==1 and all(d['terminal'] and d['contact_event']and not d['alarms']for d in done)
    if complete:
        save=OUT/'短段预选'/(method+'_复核.json')
        row=dict(source=sha(reg),script=sha(Path(__file__)),controller=plan['controller'],trials=done,all_terminal=good,full_trial=False)
        write(save,row)
    print(method,'done',len(done),'local holds',sum(r['terminal'] for r in done),'ready for full trials',good)
if __name__=='__main__':assert __debug__;check_finished(Path(sys.argv[1]).resolve(),sys.argv[2])
