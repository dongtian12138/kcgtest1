"""Portable identity and short-gate check. Original full-run verification
always compares the entire set of locked file names and digests."""
from 支点 import *
def validate(v):
    top=BASE.parent/v
    reg=top/'统一登记.json'
    stage=read(reg)
    if '冷编译登记.py' not in stage['generator']:return
    previous=BASE.parent/'G13/统一登记.json'
    proof=read(top/'冷编译比对.json')
    prior=read(previous)
    assert proof['preflight']==sha(previous) and proof['registration']==sha(reg)
    assert proof['adapter']==sha(HERE/'独立冷核.py') and proof['code']==sha(HERE/'冷编译登记.py')
    assert proof['normal_rebuild_no_new_files'] and proof['verified_bytes'] and not proof['score_included']
    assert len(proof['prior_unscored_input'])==64
    for k in ('cases','common_toml','expanded','parameters','actions','controller_delta','short_gate',
              'other_slices','proof_measure','name','observer','charge','allocation','source_patch'):
        assert stage[k]==prior[k],k
    for obj in (prior,stage):
        assert sha(BASE.parent/obj['version']/'运行差异.patch')==obj['source_patch']
        assert obj['candidate']['source']==proof['controller']
        assert all(sha(HERE/k)==h for k,h in obj['generator'].items())
    old=proof['initial'];new=proof['actual'];mapping=proof['mapping']
    assert old==prior['candidate']['native'] and new==stage['candidate']['native']
    assert len(new)==len(old)==6 and set(mapping)==set(new) and set(mapping.values())==set(old)
    assert len(set(old.values()))==6
    module=lambda x:x.split('-')[0]
    assert all(module(k)==module(m) and new[k]==old[m] for k,m in mapping.items())
    aliases=proof['unregistered_duplicates']
    assert sorted(map(module,aliases))==['entry','prefix']
    assert all(k not in old and any(module(b)==module(k)and h==old[b]for b in old) for k,h in aliases.items())
    main=stage['short_gate']
    assert len(main)==5 and [q['tag'] for q in main]==[y['tag']for y in stage['cases']]
    def pilot(key,token):
        f=OUT/'短段核对'/stage['name']/(key+'.json');x=read(f)
        assert token==sha(f)and x['source']==sha(OUT/'短段'/stage['name']/f.name)
        assert x['motion_digest']==stage['controller_delta']and not x['score']
        return x
    for q in main:
        x=pilot(q['id'],q['test'])
        assert x['terminal_observed'] and x['sole_permit'] and q['hold']
        assert q['signed']==x['source']and q['peak']==x['max_N']
    assert len(stage['other_slices'])==2
    for q in stage['other_slices']:
        x=pilot(q['key'],q['sha'])
        assert not x['sole_permit'] and not x['terminal_observed']
    print('preflight excluded, new file set sealed, native content identical, 5 pilot holds + 2 withheld')
if __name__=='__main__':assert __debug__;validate(sys.argv[1])
