"""Keep V9's physical verification, force analysis and ordered ledger.
Only the identity check for the changed geometry estimator is extended."""
import sys
from pathlib import Path
from 扇区入口 import identity,paths,sha,read
from 同参核查 import procedure,native
from 顺序核查 import inspect_case,inputs,adapter
from 顺序票据 import trace
from 比对实参 import canonical
def run(L,z,v,tag,job):
    assert v=='V10'and job in ('check','verify','evidence')
    u,g,e,o=paths(z,v);old=z/'构建/A/模型';m=e/'A/模型';t=e/'整程'/tag
    ident=procedure(inspect_case,identity=identity)
    def check(*args):
        value=ident(*args)
        seal=read(o/'统一登记.json')
        if tag in seal['earlier_optical_check'] and (t/'finish/request.json').is_file():
            q=o.parent/'扇区检验'/(tag+'.json')
            assert sha(q)==seal['earlier_optical_check'][tag]
            assert canonical(read(t/'finish/request.json')['corridor'])==read(q)['results'][0]['signal']
            assert read(q)['proposal']==sha(m/'finish/cable_view.py')
        return value
    audit=procedure(inputs,inspect_case=check)
    def proved(*args):
        doc,b=audit(*args);b.update(version_audit=sha(Path(__file__)))
        return doc,b
    if job=='check':
        _,x=proved(L,old,m,t);print(v,tag,x['registered_motion'],x['legacy_differences']);return
    before=[sha(t/k)for k in ('manifest.json','result.json')]
    if job=='verify':procedure(native.verify,validate_trial=check)(L,z,e,tag)
    else:
        procedure(adapter(),inputs=proved)(L,z,e,tag,o/'地面')
        a=read(o/'地面/整程'/(tag+'.json'))
        if a.get('regrasp'):
            y=trace(a['regrasp'],a['gap']);assert y==a['witness_epochs']
            assert all(r['opposite']=='0' for r in a['pair'])
            if y['permitted']:assert not y['canceled_at']or y['permitted']['first']>y['canceled_at']
        assert not a['passed'] and a['grade']==read(t/'result.json')['outcome']
    assert before==[sha(t/k)for k in ('manifest.json','result.json')]
if __name__=='__main__':assert __debug__;run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),*sys.argv[3:])
