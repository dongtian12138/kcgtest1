"""STEP/XCAF assemblies, instance manifests and display tessellations. Lengths in mm."""
from 几何库 import *
from OCP.BRepMesh import BRepMesh_IncrementalMesh
import gc
manifest=data/'parts.json'
names={
    'housing':'金属壳体与尾端','coupling_ring':'连接螺套','wave':'波形垫圈','moving':'动棘轮','fixed':'静棘轮与尾部卡环',
    'shield':'屏蔽簧片','shield_ring':'屏蔽固持环','seal_support':'界面密封垫',
    'insert':'绝缘基座','face':'插孔导入口','bond':'封接层','grommet':'尾部封线体','mark':'后释放蓝带',
    'blue':'后释放蓝带','red':'到位指示红带','lip':'界面密封凸台','hood':'备选插孔护筒',
    'sleeve':'备选插孔压接体','leaf':'备选插孔簧片','gasket':'周边密封圈','collet':'接触件保持套','insulator_rim':'尾部绝缘环'}
groups=['socket','plug','ring','drive','wave']
def parts(aux=False):
    dest=[]
    for f in sorted((root/'验证/备选' if aux else datalog).glob('*.json')):
        p=json.loads(f.read_text());name=p['name'];short=name[4:]
        if short=='rear':continue
        file=(data/'备选/插孔' if aux else partpath)/(name+'.step')
        if short=='housing':
            file=data/'CAD'/(name[:4]+'one_piece.step')
            p['volume_mm3']+=json.loads((datalog/(name[:4]+'rear.json')).read_text())['volume_mm3']
        dest.append(dict(name=name,label=names[short],file=str(file.relative_to(data)),material=p['material'],
            color=p['color'],group=p['group'],count=p['n'],volume=p['volume_mm3'],xyz=p.get('translations_mm',[[0,0,0]])))
    assert len(dest)==(3 if aux else 25)
    assert all((data/p['file']).exists()for p in dest)
    (data/'备选/插孔.json' if aux else manifest).write_text(json.dumps(dest,indent=1,ensure_ascii=False))
    return dest
def mesh(s,d):
    name=d['name']
    fine=len(d['xyz'])==1 and name.endswith(('_housing','_coupling_ring','_fixed','_moving','_wave','_blue','_red','_mark','_insulator_rim','_gasket','_shield_ring'))
    if fine:tol,alpha=.011,.090
    elif len(d['xyz'])>1:tol,alpha=.006,.325
    else:tol,alpha=.012,.230
    # Absolute chord error is independent of component dimensions.
    BRepMesh_IncrementalMesh(s.wrapped,tol,False,alpha,False)
    v,t=s.tessellate(.4)
    v=np.array([x.toTuple() for x in v],dtype='<f4');t=np.array(t,dtype='<i4')
    folder=root/'构建/mesh';folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/(name+'.npz'),v=v,f=t)
    print(name,len(v),len(t),flush=True)
def piece(p,draw,make):
    s=cq.importers.importStep(str(data/p['file'])).val()
    assert len(s.Solids())==p['count'] and s.isValid(),p['name']
    name=p['name']
    if draw:mesh(s,p)
    if make:
        color=cq.Color(*[int(p['color'][i:i+2],16)/255. for i in (1,3,5)])
        if len(p['xyz'])==1:return cq.Assembly(s,name=name,color=color)
        part=cq.Assembly(name=name+'_array')
        for i,loc in enumerate(p['xyz']):
            part.add(s,name=name+'_%03d'%(i+1),loc=cq.Location(V(*loc)),color=color)
        return part
def combined(draw,make):
    blocks={g:cq.Assembly(name=g.capitalize())for g in groups}
    a=parts();extra=parts(True)
    for d in a:
        p=piece(d,draw and ('update'not in sys.argv or d['name']in sys.argv),make)
        if make:blocks[d['group']].add(p)
    if make:
        folder=data/'CAD'
        plug=cq.Assembly(name='J599_26FJ35PN_no_pins')
        for k in groups[1:]:plug.add(blocks[k])
        rec=blocks['socket']
        sep=cq.Assembly(name='J599_25_35_N_R2_open')
        sep.add(rec);sep.add(plug,loc=cq.Location((0.,0.,18.)))
        for path,package in [('J599_20FJ35SN',rec),('J599_26FJ35PN',plug),('J599_pair',sep)]:
            dest=folder/(path+'.step')
            package.export(str(dest))
            print('export',path,dest.stat().st_size,flush=True)
    kit=cq.Assembly(name='Optional_Socket_contacts_only')
    for d in extra:
        s=piece(d,draw and ('update'not in sys.argv or d['name']in sys.argv),make)
        if make:kit.add(s)
    if make:
        kit.export(str(data/'备选'/'S20_optional_contacts.step'))
        alt=cq.Assembly(name='J599_25_35_N_R2_female_only')
        alt.add(rec);alt.add(kit);alt.add(plug,loc=cq.Location((0.,0.,18.)))
        alt.export(str(data/'CAD/J599_pair_socket_metal.step'))
        print('export with sockets',flush=True)
def reread():
    a=json.loads(manifest.read_text())
    report={}
    for path,group in [('J599_20FJ35SN',{'socket'}),('J599_26FJ35PN',set(groups[1:])),('J599_pair',set(groups)),('J599_pair_socket_metal',set(groups)),('S20_optional_contacts',{'socket'})]:
        dest=data/'CAD'/(path+'.step')
        if path.endswith('socket_metal'):a=a+json.loads((data/'备选/插孔.json').read_text())
        if path.startswith('S20_'):
            dest=data/'备选'/(path+'.step')
            a=json.loads((data/'备选/插孔.json').read_text())
        obj=cq.importers.importStep(str(dest))
        solids=obj.solids().vals()
        expected=sum(d['count']*len(d['xyz']) for d in a if d['group'] in group)
        assert len(solids)==expected,(len(solids),expected)
        valid=all(s.isValid() for s in solids)
        ref=sum(d['volume']*len(d['xyz']) for d in a if d['group'] in group)
        value=sum(shapeProps(s)['volume_mm3'] for s in solids)
        err=value/ref-1
        print('read',path,valid,expected,value,err,flush=True)
        assert valid and abs(err)<1e-6
        report[path]=dict(expected=expected,solids=len(solids),volume_mm3=value,rel_error=err,valid=valid)
        (root/'验证/几何/总图回读.json').write_text(json.dumps(report,indent=2))
        del obj,solids;gc.collect()
if __name__=='__main__':
    if 'mesh'in sys.argv or 'cad'in sys.argv:combined('mesh'in sys.argv,'cad'in sys.argv)
    if 'read' in sys.argv:reread()
