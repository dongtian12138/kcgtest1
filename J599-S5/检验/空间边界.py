"""Conservative broad phase for the finite insert tables and the plane stop.
Reproduce the exact change relative to the qualified near-field snapshots.
The sleeve / receptacle triangle intersection test is always active."""
from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parents[1];V=root/'验证/空间边界'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def overlay(s):
    a='    void detail(const Pose& rel){'
    b='    // The insert and the annular seat belong to the plug body.\n    // The entire body fits in a sphere hypot(24,31) about its datum.\n    // The entire receptacle is inside a cylinder hypot(23,23).\n    // This is a sufficient disjointness proof in the socket frame.\n    // It does not replace the separate finite thread mesh or guide collisions.\n    static bool outside_both(const Pose& rel){\n        const double reach=std::hypot(24.,31.)+std::hypot(23.,23.);\n        return (rel.p[0]*rel.p[0]+rel.p[1]*rel.p[1])>reach*reach;\n    }\n    void detail(const Pose& rel){'
    c='        interface.contacts(rel,pack);'
    d='        if(outside_both(rel)){\n            // Zero the response and lip flags on genuine separation.\n            // remember() discharges any remaining tangential storage.\n            interface.band_radial=interface.band_elastic=interface.band_offset=interface.band_station=0.;\n            interface.band_count=0;\n            std::fill_n(interface.reversed,128,false);\n        }else interface.contacts(rel,pack);'
    e='        if(rel.p[2]<-13.8){'
    f='        if(rel.p[2]<-13.8 && !outside_both(rel)){'
    for u,w in [(a,b),(c,d),(e,f)]:
        if s.count(u)!=1:raise ValueError(u)
        s=s.replace(u,w)
    return s

def final_header(s):
    s='#include <sstream>\n'+overlay(s)
    s=s.replace('    void contact(){',(V/'前口模型.inc').read_text()+'    void contact(){')
    s=s.replace('        mesh.scan(A);','        mesh.scan(A);\n        front_rim(A);')
    for pair in ['kind[i]!=THREAD && kind[i]!=STOP','kind[i]!=THREAD&&kind[i]!=STOP']:
        s=s.replace(pair,pair+'&&kind[i]!=OTHER')
    s=s.replace('const bool flank=kind[i]==THREAD;', 'const bool flank=kind[i]==THREAD||kind[i]==OTHER;')
    return s.replace('balanced_step();remember();','balanced_step();log_inlet();remember();')
def sampling(s):
    return s.replace('if(kind[i]==THREAD)o[46]', 'if(kind[i]==THREAD||kind[i]==OTHER)o[46]').replace('const bool thread=kind[i]==THREAD;', 'const bool thread=kind[i]==THREAD||kind[i]==OTHER;').replace('o[19]=forces[GUIDE];','o[19]=forces[GUIDE]+forces[OTHER];')
def archived(p,digest):
    """An immutable near-field hash can differ only by the two declared disjointness and rim-contact changes."""
    if sha(p)==digest:return True
    if p.name=='连续求解.cpp':
        a=V/'初版采样.cpp'
        return sha(a)==digest and sampling(a.read_text())==p.read_text()
    if p.name!='plant.hpp' or p.parent.name!='finish':return False
    old=V/'已验近场.hpp'
    return sha(old)==digest and final_header(old.read_text())==p.read_text()
def verify(k):
    d=root/'装配'/k
    x=read(d/'运行清单.json')
    assert x['base']==sha(d/'model_provenance.json')
    assert x['model']['target']==k
    for name,t in x['model']['diff'].items():
        assert sha(d/name)==t['output'],(name,k)
    assert archived(d/'finish/plant.hpp',read(d/'model_provenance.json')['diff']['finish/plant.hpp']['output'])
    return x
