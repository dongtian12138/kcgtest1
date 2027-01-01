"""Verify the exact boundary between the frozen control and the independently
declared pressure solver. No re-grading or previously solved force fed back.
"""
from 公用 import *
from 压力版本 import check,verified_text,key,digest
from 控制身份 import registered

def pair(a,b):
    p,q=spec(a),spec(b)
    assert check(p)=='published'and check(q)=='balance_after_limit'
    assert registered(a)==registered(b) and p['settings']==q['settings']
    assert p['baseline']==q['baseline'] and p['original']==q['original']
    assert p['reference']==q['reference']and p['bench']==q['bench']
    files=sorted(k for k in p['assembly'].keys()|q['assembly'].keys()if p['assembly'].get(k)!=q['assembly'].get(k))
    assert set(files)-{'finish/overlap.o'}=={key}
    assert (cmodel(b)/key).read_text()==verified_text((cmodel(a)/key).read_text())
    assert sha(O/b/'数值求解差异.patch')==q['pressure_solver']['patch']
    segments={}
    for section in ['.text','.nv_fatbin']:
        da=[sp.check_output(['objcopy','--dump-section',section+'=/dev/stdout',cmodel(k)/'finish/overlap.o','/dev/null']) for k in [a,b]]
        assert da[0]==da[1] and len(da[0])>1000
        segments[section]=hashlib.sha256(da[0]).hexdigest()
    points=read(O/'P66/记录/C_L19/试插求解对照.json')
    subset={k:points['runs'][k]for k in ('stock','long','polish','tight_tail')}
    assert q['pressure_solver']['compared']==digest(json.dumps(subset,sort_keys=True,separators=(',',':')))
    proof=dict(before=a,after=b,prior_root=p['root'],new_root=q['root'],controller=registered(b),
         parameters=q['settings'],different_files=files,geometry_engine_sections=segments,
         comparison=sha(Path(__file__)),direct_solver=q['pressure_solver'],same_score=q['assembly']['finish/evaluate.py'])
    write(O/b/'同算法数值对照.json',proof)
    print(a,b,registered(b),files)
def readback(v,t):
    p,g,o=paths(v,t)
    base,prior,before=paths('P66','C_L19')
    assert t=='C_L19' and v!='P66' and read(o/'登记.json')['from_tray']
    assert sha(o/'设定.toml')==sha(before/'设定.toml')
    assert read(o/'登记.json')['scene']==read(before/'登记.json')['scene']
    import numpy as np
    assert read(p/'pickup/prefix.json')['steps']==read(base/'pickup/prefix.json')['steps']
    with np.load(p/'pickup/state.npz')as a,np.load(base/'pickup/state.npz')as b:
        assert set(a.files)==set(b.files)
        assert all(a[k].shape==b[k].shape and a[k].dtype==b[k].dtype and a[k].tobytes()==b[k].tobytes() for k in a.files)
    assert sha(g/'0.f64')==sha(prior/'0.f64')
    from 进度 import raw
    from 起点与独立整程 import diff
    A=raw(g/'1.f64',22);B=raw(prior/'1.f64',22)
    C=raw(D/'P66/试插检验/C_L19/polish/meter/1.f64',22)
    eq0=diff(A,B);eq1=diff(A,C)
    assert len(B)==214100 and eq0==len(B)
    rec=dict(v=v,t=t,primary=sha(o/'登记.json'),base=sha(before/'求解中止.json'),
        solver=check(spec(v)),controller=registered(v),transfer=sha(g/'0.f64'),
        actual_steps=len(A),before_error_same=eq0,same_as_ungraded=eq1,pilot_steps=len(C),
        primary_file=sha(g/'1.f64'),pilot_sha=sha(D/'P66/试插检验/C_L19/polish/meter/1.f64'),
        whole_entry_equal=(len(A)==len(C)==eq1),analysis=sha(Path(__file__)))
    assert (p/'finish/request.json').exists() or (p/'result.json').exists()or (p/'incomplete.json').exists()
    write(o/'独立重跑试插核对.json',rec)
    print(t,eq0,eq1,len(A),len(C))
if __name__=='__main__':assert __debug__;globals()[sys.argv[1]](*sys.argv[2:])
