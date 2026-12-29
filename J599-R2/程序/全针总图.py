"""Build only the extra C assets. The original open and socket-only exports are unchanged."""
from 总图 import *
from j599.builds import parts_for
def manifest_pins():
    names={'P26_pin':'插针与压接筒','P26_lip_full':'撑开后的界面密封凸台','P26_seal_support_full':'撑开后的界面密封垫'}
    rows=[]
    for name,label in names.items():
        r=json.loads((root/'验证/备选针'/(name+'.json')).read_text())
        file=data/'备选/插针'/(name+'.step')
        rows.append(dict(name=name,label=label,file=str(file.relative_to(data)),material=r['material'],
          color=r['color'],group=r['group'],count=r['n'],volume=r['volume_mm3'],xyz=r.get('translations_mm',[[0,0,0]])))
    (data/'备选/插针.json').write_text(json.dumps(rows,indent=1,ensure_ascii=False))
def stations():
    prefix='J599_25_35_N_'
    blocks={g:cq.Assembly(name=g.capitalize())for g in groups}
    for p in parts_for('C'):
        name=p['name']
        draw=name.endswith(('_full','_pin')) or not (root/'构建/mesh'/(name+'.npz')).exists()
        blocks[p['group']].add(piece(p,draw,True))
    plug=cq.Assembly(name='J599_26FJ35PN_128_pins')
    for k in groups[1:]:plug.add(blocks[k])
    rec=blocks['socket']
    sep=cq.Assembly(name=prefix+'full')
    sep.add(rec);sep.add(plug,loc=cq.Location((0.,0.,18.)))
    for path,package in [('J599_20FJ35SN_full',rec),('J599_26FJ35PN_full',plug),('J599_pair_full',sep)]:
        dest=data/'CAD'/(path+'.step')
        package.export(str(dest))
        print('export',path,dest.stat().st_size,flush=True)
def check():
    rootfile=root/'验证/几何/满针总图回读.json'
    a=parts_for('C');report={}
    for name,group in [('J599_20FJ35SN_full',{'socket'}),('J599_26FJ35PN_full',set(groups[1:])),('J599_pair_full',set(groups))]:
        path=data/'CAD'/(name+'.step')
        obj=cq.importers.importStep(str(path))
        solids=obj.solids().vals()
        expected=sum(d['count']*len(d['xyz'])for d in a if d['group'] in group)
        valid=all(s.isValid()for s in solids)
        ref=sum(d['volume']*len(d['xyz']) for d in a if d['group'] in group)
        value=sum(shapeProps(s)['volume_mm3'] for s in solids)
        err=value/ref-1.
        print('read',name,valid,len(solids),value,err,flush=True)
        assert valid and len(solids)==expected and abs(err)<1.e-6
        report[name]=dict(expected=expected,solids=len(solids),volume_mm3=value,rel_error=err,valid=valid)
        rootfile.write_text(json.dumps(report,indent=2))
        del obj,solids;gc.collect()
if __name__=='__main__':
    if 'read' not in sys.argv:manifest_pins();stations()
    if 'write' not in sys.argv:check()
