"""Size lookup tables from the loaded MuJoCo model. Classification only.
No threshold, command, contact stiffness or evaluation rule is changed.
"""
from pathlib import Path
def install(d):
    body=d/'physics/contact.hpp';bar=d/'physics/bars.hpp'
    t=body.read_text()
    if 'struct Topology {'not in t or 'tip[1024]'not in t:
        raise ValueError('unrecognized geometry lookup')
    assert t.count('tip[1024]{}')==1 and t.count('m->ngeom >= 1024')==1 and t.count('explicit Topology(const mjModel *m) {')==1
    t=t.replace('#include <array>','#include <array>\n#include <vector>',1)
    t=t.replace('tip[1024]{}, band = -1;', 'band = -1;\n    std::vector<int> tip;')
    t=t.replace('explicit Topology(const mjModel *m) {','explicit Topology(const mjModel *m) : tip(m->ngeom, -1) {')
    t=t.replace('m->ngeom >= 1024','m->ngeom <= 0')
    t=t.replace('tip[i] =','tip.at(i) =').replace('b.tip[p]','b.tip.at(p)').replace('b.tip[q]','b.tip.at(q)')
    assert 'std::vector<int> tip;'in t and 'tip['not in t
    body.write_text(t)
    b=bar.read_text()
    assert 'int kind[224]{}, points' in b and 'explicit Bars(const mjModel *m) {'in b
    b=b.replace('#include <string>','#include <string>\n#include <vector>')
    b=b.replace('int kind[224]{}, points','std::vector<int> kind;\n    int points')
    b=b.replace('explicit Bars(const mjModel *m) {','explicit Bars(const mjModel *m) : kind(m->ngeom, 0) {')
    b=b.replace('kind[i] =','kind.at(i) =').replace('kind[ids[0]]','kind.at(ids[0])').replace('kind[ids[1]]','kind.at(ids[1])')
    assert 'kind['not in b
    bar.write_text(b)
    for f in ('physics/transit.cpp','physics/insert.cpp','physics/tail.hpp','finish/plant.hpp'):
        p=d/f;t=p.read_text()
        assert t.count('j35meter::sample(')==1 and t.count('.tip,')==1,f
        t=t.replace('.tip,','.tip.data(),')
        t=t.replace('sys.tip[a]','sys.tip.at(a)').replace('sys.tip[b]','sys.tip.at(b)')
        p.write_text(t)
    f=d/'physics/digit_meter.hpp';t=f.read_text()
    assert t.count('if(x<0||y<0)continue;')==1
    t=t.replace('if(x<0||y<0)continue;','''if(x<0||y<0)continue;
            if(x>=m->ngeom||y>=m->ngeom)throw std::runtime_error("invalid digit contact id");''')
    t=t.replace('int who=u<0?v:u;','''int who=u<0?v:u;
            if(who<0||who>=3)throw std::runtime_error("invalid digit group");''')
    f.write_text(t)
