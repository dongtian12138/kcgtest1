"""STEP/XCAF assemblies, instance manifests and display tessellations. Lengths in mm."""
from 几何库 import *
from OCP.BRepMesh import BRepMesh_IncrementalMesh
import gc
manifest=data/'parts.json'
names={
    'pin':'22D 插针','lip_full':'装针密封凸台','seal_support_full':'装针密封垫','keeper':'双片簧保持环','blades':'止退双片簧','housing':'金属壳体与尾端','coupling_ring':'连接螺套',
    'shield':'屏蔽簧片','shield_ring':'屏蔽固持环','seal_support':'界面密封垫',
    'insert':'绝缘基座','face':'插孔导入口','bond':'封接层','grommet':'尾部封线体','mark':'后释放蓝带',
    'blue':'后释放蓝带','red':'到位指示红带','lip':'界面密封凸台','hood':'插孔护筒',
    'sleeve':'插孔压接体','leaf':'插孔簧片','gasket':'周边密封圈','collet':'接触件保持套','insulator_rim':'尾部绝缘环'}
groups=['socket','plug','ring']
def parts():
    dest=[]
    for f in sorted(datalog.glob('*.json')):
        p=json.loads(f.read_text());name=p['name'];short=name[4:]
        if short=='rear':continue
        file=partpath/(name+'.step')
        if short=='housing':
            file=data/'CAD'/(name[:4]+'one_piece.step')
            p['volume_mm3']+=json.loads((datalog/(name[:4]+'rear.json')).read_text())['volume_mm3']
        dest.append(dict(name=name,label=names[short],file=str(file.relative_to(data)),material=p['material'],
            color=p['color'],group=p['group'],count=p['n'],volume=p['volume_mm3'],xyz=p.get('translations_mm',[[0,0,0]])))
    assert len(dest)==28
    assert all((data/p['file']).exists()for p in dest)
    manifest.write_text(json.dumps(dest,indent=1,ensure_ascii=False))
    return dest
def mesh(s,d):
    name=d['name']
    fine=len(d['xyz'])==1 and name.endswith(('_housing','_coupling_ring','_fixed','_moving','_wave','_blue','_red','_mark','_insulator_rim','_gasket','_shield_ring'))
    if name=='P26_blades':tol,alpha=.002,.10
    elif fine:tol,alpha=.011,.090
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

def combined():
    blocks={g:cq.Assembly(name=g.capitalize())for g in groups}
    rows=parts();folder=data/'CAD'
    for d in rows:
        p=piece(d,True,True)
        blocks[d['group']].add(p)
    plug=cq.Assembly(name='M3_26FJ35PN_with_contacts')
    for k in groups[1:]:plug.add(blocks[k])
    rec=blocks['socket'];pair=cq.Assembly(name='M3_25_35_N')
    pair.add(rec);pair.add(plug,loc=cq.Location((0.,0.,18.)))
    for path,package in [('M3_20FJ35SN',rec),('M3_26FJ35PN',plug),('M3_pair',pair)]:
        dest=folder/(path+'.step')
        package.export(str(dest))
        print('export',path,dest.stat().st_size,flush=True)
    mesh=root/'构建/mesh'
    for r in rows:r.update(kind=r['material'],paint=r['color'],art=False,aux=False,mask='C')
    (mesh/'design.json').write_text(json.dumps(dict(config=config,parts=rows),indent=1,ensure_ascii=False))
def reread():
    a=json.loads(manifest.read_text());report={}
    for path,group in [('M3_20FJ35SN',{'socket'}),('M3_26FJ35PN',set(groups[1:])),('M3_pair',set(groups))]:
        dest=data/'CAD'/(path+'.step')
        obj=cq.importers.importStep(str(dest))
        solids=obj.solids().vals()
        expected=sum(d['count']*len(d['xyz'])for d in a if d['group'] in group)
        assert len(solids)==expected,(len(solids),expected)
        valid=all(s.isValid()for s in solids)
        ref=sum(d['volume']*len(d['xyz'])for d in a if d['group'] in group)
        value=sum(shapeProps(s)['volume_mm3']for s in solids)
        err=value/ref-1
        print('read',path,valid,expected,value,err,flush=True)
        assert valid and abs(err)<1.e-6
        report[path]=dict(expected=expected,solids=len(solids),volume_mm3=value,rel_error=err,valid=valid)
        (root/'验证/几何/总图回读.json').write_text(json.dumps(report,indent=2))
        del obj,solids;gc.collect()
if __name__=='__main__':
    if 'read'not in sys.argv:combined()
    if 'write' not in sys.argv:reread()
