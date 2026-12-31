"""Extend the release log reader for same-grasp evidence only.
The original full-course evaluator, geometry, loads, actual departure,
camera verification and 3 s + 60 s observation code are not modified."""
from 支点 import *
from 整程入口 import paths,identity,procedure
from 同参核查 import native,observe
from 顺序核查 import inspect_case,inputs
from 末段判读 import check
from 单握 import swap
import inspect,subprocess as sp
def instrument():
    # The original volatile observer assumes two *different* grips.
    # Only its historical claim ordering is replaced. The independently
    # measured success and hold evaluation above it remain byte-identical.
    s=inspect.getsource(observe.evidence)
    i=s.index("        initial=[q for q in result['regrasp']")
    j=s.index("            cameras=meter/'camera'",i)
    before=s[:i];tail=s[j:]
    s=before+"""        att=same_grip(result,r,out)
        result['witness_epochs']=att
        result['witness_order']='same_grasp_directional_proof'
        if hold:
            assert len(proof_rows)==1 and att['permitted']
            assert all(proof_rows[0][k]=='1' for k in ('valid','balanced','work','views','original'))
            assert proof_rows[0]['ambiguous']==proof_rows[0]['repeat']=='0'
            assert int(proof_rows[0]['turn'])==att['permitted']['turn']
"""+tail
    assert s.startswith(before)and s.endswith(tail)
    s=s.replace('script=sha(Path(__file__))','script=adapter_id,base_reader=sha(Path(__file__))')
    s0=procedure(inspect_case,identity=identity)
    recheck=procedure(inputs,inspect_case=s0)
    env=dict(observe.evidence.__globals__,inputs=recheck,same_grip=check,adapter_id=sha(Path(__file__)))
    exec(compile(s,'<one-grip evidence only>','exec'),env)
    return env['evidence']
def process(L,z,v,tag,op):
    u,g,e,o=paths(z,v);dest=o/'地面';m=e/'A/模型';t=e/'整程'/tag
    auth=identity(z,v);input0=read(t/'input.json')
    assert all(input0['source'][k]==h for k,h in auth['controller_delta'].items())
    assert op in ('verify','evidence','all')
    old=[sha(t/k)for k in ['result.json','manifest.json']]
    if op in ('verify','all'):
        procedure(native.verify,validate_trial=procedure(inspect_case,identity=identity))(L,z,e,tag)
    if op in ('evidence','all'):
        opt=o/'光学';opt.mkdir(exist_ok=True,parents=True)
        if (t.with_name(tag+'-meter')/'camera/optics.jsonl').is_file() and not (opt/(tag+'_full.json')).is_file():
            viewer=W/'交付件/校正双环境/回放数据'
            env=dict(os.environ,J35_REPLAY_DISPLAY=str(viewer))
            sp.run([sys.executable,'-Bu',HERE.parent/'复握/图像复核.py',m,t,t,opt,'full'],cwd=m,check=True,env=env)
            assert sha(viewer/'腕座.js')==read(opt/(tag+'_full.json'))['mount']
        instrument()(L,z,e,tag,dest)
        r=read(dest/'整程'/(tag+'.json'))
        assert r['receipt']['trial_result']==old[0] and r['receipt']['trial_manifest']==old[1]
        assert not r['passed']and r['original_evaluator_unchanged']
        assert r['grade']==read(t/'result.json')['outcome']
        print(tag,'mechanical',r['mechanical_observation'],'score',r['grade'],'peak',max(r['forces']['峰N']))
    assert old==[sha(t/k)for k in ['result.json','manifest.json']]
if __name__=='__main__':
    assert __debug__;process(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),*sys.argv[3:6])
