"""Align legacy B4 display constants only, after building the model.
None of these presentation files is a simulation input. Check this explicitly.
"""
from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parents[1]
def sha(p):
    with p.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def esc(t):
    return ''.join(c if ord(c)<128 else '\\u%04X'%ord(c)for c in t)
def prepare(build,dest):
    meta=json.loads((build/'model_provenance.json').read_text());k=meta['target']
    spec=root.parent/('TE-D38999-J35-M3'if k=='TE'else'J599-S3')/'模型/spec.json'
    assert sha(spec)==meta['law']['config']
    s=json.loads(spec.read_text())['shell']
    sim=json.loads((root/'模型/运行版本.json').read_text())['models'][k]['source']
    old=build/'replay'
    targets={'export.py':[('-31.0134,30.,80.',f"-{s['plug_length']},30.,80.")]}
    for script in ('ui.js','bundle.js'):
        fn=esc if script=='bundle.js'else str
        targets[script]=[('14.605',str(s['shoulder'])),
             (fn('三指已经撤离。末 3 秒止口反力最低 '),fn('保持段内，末 3 秒止口反力最低 ')),
             (fn(' N，螺纹与 128 个针位的载荷组持续受载。'),fn(' N。撤手和接触件状态见本次判定。'))]
    changes={}
    for name,items in targets.items():
        p=old/name;rel=p.relative_to(build).as_posix()
        assert rel not in sim and rel not in meta['diff']
        initial=sha(p);src=p.read_text()
        for a,b in items:
            if src.count(a)!=1:raise ValueError((rel,a,src.count(a)))
            src=src.replace(a,b)
        p.write_text(src);changes[rel]=dict(source=initial,output=sha(p))
    cert=dict(model=sha(build/'model_provenance.json'),scope='legacy export labels only',body_end_mm=s['plug_length'],
        seat_mm=s['shoulder'],changes=changes)
    dest.write_text(json.dumps(cert,indent=2)+'\n')
if __name__=='__main__':
    import sys
    prepare(Path(sys.argv[1]),Path(sys.argv[2]))
