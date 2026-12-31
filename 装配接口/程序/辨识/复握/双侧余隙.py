"""One-sided contradiction of seating, measured from either camera's own
flange. This rule can veto an old permission. It cannot add a permission.
One quantum is a screening design choice, not a certified error bound."""
def test(evidence,step):
    z=evidence['readings']
    usable=set(z)=={'wrist','fixed'}and all(u.get('status')in ('unconfirmed','gap')for u in z.values())
    clear=usable and all(u['minimum_mm']>step for u in z.values())
    original=usable and all(u['status']=='unconfirmed'and abs(u['center_mm'])<=u['margin_mm']
                 and abs(u['minimum_mm'])<=u['margin_mm']for u in z.values())
    return bool(original),bool(clear),bool(original and not clear)
if __name__=='__main__':
    from pathlib import Path
    import json,hashlib
    here=Path(__file__).resolve();v=here.parents[3]/'验证/换抓'
    def read(p):return json.loads(p.read_text())
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    history=v/'光学/M2正例.json';rows=[]
    for r in read(history)['records']:
        step=.1  # Both registered protocols have a 0.10 mm depth step.
        a,b,c=test(r['inspection'],step)
        rows.append(dict(id=r['number'],old=a,visible=b,updated=c,step=step))
    assert sum(x['old']for x in rows)==sum(x['updated']for x in rows)==18
    details=[]
    for prefix,tag in [('','A_L05'),('提前验证','A_L05'),('静置验证','A_L01'),('定心验证','A_L09')]:
        base=v/prefix;f=base/'光学'/(tag+'_full.json');p=base/'地面/整程'/(tag+'.json')
        entry=read(p);g=read(f)
        assert g['condition']=='standard' and entry['cameras']['report']==sha(f)
        old,clear,permit=test(g['sensors'],.1)
        assert old==g['compatible'] and old
        details.append(dict(tag=tag,variant=prefix,reading=sha(f),motion=sha(p),old=old,visible=clear,updated=permit,
                      physical=entry['mechanical_observation'],vals=[u['minimum_mm']for u in g['sensors']['readings'].values()]))
        print(prefix or 'first',tag,old,clear,permit,entry['mechanical_observation'])
    out=v/'余隙';out.mkdir(exist_ok=True,parents=True)
    result=dict(code=sha(here),history=sha(history),previous=rows,current=details,scored=False)
    (out/'只读复核.json').write_text(json.dumps(result,ensure_ascii=False,indent=1)+'\n')
