"""Match all four external challenges to the L environment that supplies
their initial distribution. Do not copy its pose or its initial-state hash."""
from 台位 import *
from 独立来料 import templates,frozen,verify
from 展开核查 import expanded
def compare(v):
    selected=verify()
    ref=spec(v);rows=[]
    for t,source in templates.items():
        a,cfg,c,path=target(v,t)
        b,tmp,prior,baseline=target(v,source)
        assert a['case']==item(t)[2] and int(a['case'].split('_')[0])==a['scene']['id']==c['id']==selected['selected']
        assert a['scene']['id']!=b['scene']['id'] and a['scene']==dict(b['scene'],id=c['id'])
        assert set(c)=={'id','supply'}and c['supply']==prior['supply']=='edge'
        assert cfg==tmp==configuration(v,t)and path==baseline
        same={k for k in b if a[k]==b[k]}
        different={k for k in b if a[k]!=b[k]}
        assert different=={'scene','experiment','case'} and a['extra_draw']==sha(frozen)
        assert {'program','controller','assessment','recipe','motion','lock','contact','harness','rig'}<=same
        assert a['original']==sha(path/'input.json')
        rows.append(dict(name=t,template=source,controller=a['controller'],program=a['program'],scene=a['scene'],
              old_id=b['scene']['id'],comparator=a['original'],settings=a['recipe'],expected=a['motion'],
              trial_profile=sha(path/'harness.json'),field_changes=sorted(different),unchanged=sorted(same)))
    assert len(rows)==4 and len({k['settings']for k in rows})==2
    assert len({k['controller']for k in rows})==len({k['program']for k in rows})==1
    assert rows[0]['settings']==rows[2]['settings'] and rows[1]['settings']==rows[3]['settings']
    write(O/v/'独立供件预登记.json',dict(supplemental=True,scored=False,actual_runs=0,proposal=sha(frozen),
        stage='configuration_only',version=v,algorithm=ref['root'],rule=sha(Path(__file__)),launcher=sha(HERE/'台位.py'),matrix=rows))
    print(v,'profile-only',[(k['name'],k['scene']['mode'],k['scene']['condition']) for k in rows])
if __name__=='__main__':assert __debug__;compare(sys.argv[1])
