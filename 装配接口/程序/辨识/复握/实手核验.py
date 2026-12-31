"""Independently verify a completed ground run. In main.py the field hand_cad
hashes the whole scene asset. Compare that hash against its own build, then
compare every non-connector array and every triangle consumed by the cable.
Do not change any motion file or the outcome. This permits offline checking
even when the original driver stopped at its scene-file identity assertion.
"""
from pathlib import Path
import sys,os,json,hashlib,subprocess as sp
import numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent))
from 整程 import read,sha,setup,base
def surface(project,old,m,trial,ref):
    # Physical connector model is the only expected geometric difference.
    origin=project/'辨识/控制器';y=origin/'data/surfaces.npz';x=m/'data/surfaces.npz'
    curve=read(trial/'wire_contact.json');baseline=read(ref/'wire_contact.json')
    u=curve.pop('hand_cad');v=baseline.pop('hand_cad')
    assert u==sha(x)==sha(old/'data/surfaces.npz') and v==sha(y) and curve==baseline
    order=read(m/'data/source.json')['link_order']
    assert order==read(origin/'data/source.json')['link_order'] and len(order[8:])==13
    names=[f'finger_{k}_{t}'for k in order[8:]for t in ('v','f')]
    exempt={'keys'}|{k+'_'+suffix for k in ('body','socket','nut','core','band') for suffix in ('v','f')}
    matches={};different=[]
    with np.load(x,allow_pickle=False)as a,np.load(y,allow_pickle=False)as b:
        assert set(a.files)==set(b.files)
        for k in a.files:
            ab,bb=a[k],b[k]
            if ab.shape!=bb.shape or ab.dtype!=bb.dtype or ab.tobytes()!=bb.tobytes():
                assert k in exempt,k
                different.append(k)
            else:matches[k]=hashlib.sha256(ab.tobytes()).hexdigest()
    assert len(matches)>=42 and all(k in matches for k in names)
    lib=['physics/build_surface.py','physics/surface_build.cpp','physics/cable_surface.hpp','main.py']
    assert all(sha(m/k)==sha(old/k)==sha(origin/k)for k in lib)
    return dict(actual_mesh=u,baseline_mesh=v,same_fields=curve,changed_connector_arrays=different,
                matched_arrays=matches,hand_surface_arrays=names,software={k:sha(m/k)for k in lib})
def validate_trial(project,old,m,trial,ref):
    # Recheck the build manifest against the original physics without
    # using the launcher's combined scene hash as a robot-only digest.
    doc=read(m.parent/'build.json')
    assert doc['baseline']==sha(old/'model_provenance.json')==sha(m/'model_provenance.json')
    for k,v in doc['source'].items():assert sha(m/k)==v,k
    allowed={'finish/continuous.cpp','finish/drive.py','finish/native.py','control/load_guard.hpp'}
    # The pilot build replaces only the triangle enumeration with the
    # previously audited parallel implementation, including scalar fallback.
    if 'projection'in doc:
        from 端面投影 import amend
        assert doc['projection']==sha(here/'端面投影.py')
        key='twin/proof.py'
        assert doc['source'][key]==doc['changes'][key]
        expected=amend((old/key).read_text())
        if 'region'in doc:
            from 抓前定位 import center_source
            assert doc['region']==sha(here/'抓前定位.py')
            assert read(m/'model_provenance.json')['target']=='A'
            expected=center_source(expected)
        if 'full_reacquire'in doc:
            from 两帧法向 import dual
            assert doc['dual_normal']==sha(here/'两帧法向.py')
            assert doc['gap_rule']==sha(here/'双侧余隙.py')==sha(m/'finish/双侧余隙.py')
            assert doc['full_reacquire']==sha(here/'全程复证.py')
            expected=dual(expected)
        assert (m/key).read_text()==expected
        allowed.add(key)
    tag=read(m/'model_provenance.json')['target']
    root=old.parents[2]/'新策略'
    store={'A':'握位/A_L05','C':'握位/C_L01','B':'未许可复验/B_L05','TE':'握位/TE_L09'}
    prior=root/store[tag]
    for k in ['check.hpp','surface.hpp','crossing.hpp','functions.inc','overlap.cu','parallel.hpp']:
        assert sha(prior/k)==sha(m/'finish'/k),k
        allowed.add('finish/'+k)
    for f in old.rglob('*'):
        if not f.is_file()or 'bin'in f.parts or '__pycache__'in f.parts or f.suffix in ('.log','.pyc','.o','.so'):continue
        key=f.relative_to(old).as_posix()
        if key not in allowed:assert sha(m/key)==sha(f),key
    for k,h in doc['changes'].items():
        assert (k in allowed or (k.startswith('finish/')and not(old/k).exists())) and sha(m/k)==h,k
    b=read(ref/'input.json');a=read(trial/'input.json')
    assert set(a)==set(b) and not any(a[k]for k in ['reuse','branch','from_grasp','parent','entry_only','pickup_only'])
    for k in b:
        if k!='source':assert b[k]==a[k],k
    for k,v in a['source'].items():assert sha(m/k)==v,k
    assert read(trial/'harness.json')==read(ref/'harness.json')
    return surface(project,old,m,trial,ref)
def verify(project,z,e,tag):
    v,no=tag.split('_L');old=z/'构建'/v/'模型';m=e/v/'模型'
    r=e/'整程'/tag;meter=r.with_name(tag+'-meter')
    info=read(meter/'registration.json');doc=setup(project,old,v,no)
    assert doc==info['original_registration'] and doc['lab']=='地面'
    audit=validate_trial(project,old,m,r,project/'辨识/运行'/doc['lab']/doc['quality']/doc['case'])
    assert info['evaluator']==sha(m/'finish/evaluate.py')==doc['evaluator']
    assert info['controller']==sha(m/'finish/continuous.cpp')
    assert sha(m.parent/'build.json')==info['build']
    s=read(r/'result.json');h=sha(r/'result.json');stored=sha(r/'manifest.json')
    env={k:v for k,v in os.environ.items()if k not in ('PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE','KCG_ORIGINAL')and not k.startswith('J35_')}
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    path=meter/'independent.log'
    with path.open('w')as f:
        native=sp.run([sys.executable,'-Bu','main.py','--verify',r],cwd=m,stdout=f,stderr=sp.STDOUT,env=env)
        metrics=sp.run([sys.executable,'-Bu',base/'程序/峰值.py',r],cwd=base,stdout=f,stderr=sp.STDOUT,env=env)
    # Preserve failures. A separate diagnosis must never become a native pass.
    receipt=dict(external_verification=sha(path),native_rc=native.returncode,metrics_rc=metrics.returncode,
        audit_code=sha(Path(__file__)),study=sha(meter/'registration.json'),outcome=s['outcome'],
        original_result=h,manifest=stored,cable_contact_bytes=(r/'cable_hand.f64').stat().st_size,
        events={})
    for k in ['regrasp','qualification','events','datum','reserve']:
        f=r/'finish'/('trajectory.csv.'+k)
        if f.exists():receipt['events'][k]=dict(sha=sha(f),bytes=f.stat().st_size)
    (meter/'attempt.json').write_text(json.dumps(receipt,indent=1,ensure_ascii=False)+'\n')
    if metrics.returncode:raise RuntimeError('incomplete metrics, see independent.log')
    note=read(meter/'summary.json')
    assert h==sha(r/'result.json')==note['evidence_sha']and stored==sha(r/'manifest.json') and note['outcome']==s['outcome']
    proof=dict(case=tag,native_rc=native.returncode,metrics_rc=metrics.returncode,original_result=h,manifest=stored,unchanged_evaluation=info['evaluator'],environment=audit,study=sha(meter/'registration.json'),
        external_verification=sha(path),audit_code=sha(Path(__file__)),summary=sha(meter/'summary.json'),outcome=s['outcome'])
    (meter/'checked.json').write_text(json.dumps(proof,indent=1,ensure_ascii=False)+'\n')
    if native.returncode:print('native verifier did not accept this record',native.returncode,flush=True)
    print(tag,s['outcome'],len(audit['matched_arrays']),'matching arrays',flush=True)
if __name__=='__main__':
    assert __debug__;verify(*[Path(t).resolve()for t in sys.argv[1:4]],sys.argv[4])
