"""Emit small, inspectable controller deltas. No changes to the plant, signals or scoring."""
from 起点 import *
import difflib,tempfile
TURN='finish/continuous.cpp'
GRIP='control/load_guard.hpp'
def replace(txt,old,new):
    if txt.count(old)!=1:raise ValueError(old)
    return txt.replace(old,new)
def edit(key):
    c=(SRC/TURN).read_text();g=(SRC/GRIP).read_text()
    if key=='L':return {}
    if key in ['锥向','锥向随力']:
        # Angle of the approximate conical upper land, radial effort at take-up.
        c=replace(c,'support?24.:r[3]', 'support?3.*21.4*std::tan(.29):r[3]')
    if key in ['随力','锥向随力']:
        # On the upper land wrist rotation can become slip. Do not drive in
        # using the nominal lead. Cancel the servo tracking term in full.
        c=replace(c,'''v=std::clamp((7.62/360.)*speed+.26*(target+reference.ref_f-f[2])
                            +.65*(a.goal[2]-sensor.q[2]),-r[5],r[5]);''','''v=std::clamp(.26*(target+reference.ref_f-f[2])
                            +(a.goal[2]-sensor.q[2]),-r[5],r[5]);''')
    from 转速 import rate
    c=rate(key,c,replace)
    from 牵引 import limit
    c,g=limit(key,c,g,replace)
    d={file:text for file,text in [(TURN,c),(GRIP,g)] if text!=(SRC/file).read_text()}
    if key in ('深握','浅握','平面'):
        # Bias the nominal support height by the chamfer's radial width,
        # or deliberately remain on the flat barrel. No new state or signal.
        k='control/rim.hpp'
        crown={'深握':'20.1+(23.673-22.669)','浅握':'20.1-(23.673-22.669)','平面':'barrel'}[key]
        d[k]=replace((SRC/k).read_text(),'crown=20.1;',f'crown={crown};')
    if not d:raise KeyError(key)
    return d
def build(key):
    if key=='L':return SRC
    assert key.isidentifier() and key!='L'
    override=edit(key)
    dest=T/'策略'/key
    catalog=read(W/'结果/参考版本.json')['文件']
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            t=Path(tmp)/'src'
            for filename,h in catalog.items():
                p=SRC/filename
                assert sha(p)==h
                q=t/filename;q.parent.mkdir(exist_ok=True,parents=True)
                if filename in override:q.write_text(override[filename])
                else:os.link(p,q)
            (t/'bin').mkdir()
            for b in (SRC/'bin').glob('hand-*.bvh'):os.link(b,t/'bin'/b.name)
            t.rename(dest)
    for filename,h in catalog.items():
        if filename in override:assert (dest/filename).read_text()==override[filename]
        else:assert sha(dest/filename)==h
    diff=''.join(''.join(difflib.unified_diff((SRC/k).read_text().splitlines(1),v.splitlines(1),fromfile='a/'+k,tofile='b/'+k)) for k,v in override.items())
    (W/'实现'/(key+'.patch')).write_text(diff)
    return dest
if __name__=='__main__':
    for key in sys.argv[1:]:
        root=build(key)
        subprocess.run([sys.executable,'-B',L/'工具/构建.py','continuous',root],check=True)
