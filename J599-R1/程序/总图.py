"""Colored STEP assembly and triangle sources for the inspection view."""
from 几何库 import *
import json
manifest=data/'parts.json'
def parts():
    empty=[]
    names={
    'housing':'金属外壳与尾端','coupling_ring':'连接环与内牙','pawls':'防松随动球','followers':'随动球弹簧座',
    'crown_1':'防松齿圈 A','crown_2':'防松齿圈 B','shield':'屏蔽簧片','shield_ring':'屏蔽压圈','seal_support':'针侧密封垫',
    'insert':'绝缘安装板','face':'孔侧导入口','bond':'间隙填料','grommet':'尾端胶封','mark':'蓝色后释放标记',
    'blue':'蓝色后释放标记','red':'红色到位标记','pin':'插针','lip':'针侧密封凸台','hood':'插孔护套',
    'sleeve':'插孔压接体','leaf':'插孔簧片','gasket':'周边静密封','collet':'接触件保持套'}
    for f in sorted(datalog.glob('*.json')):
        p=json.loads(f.read_text());name=p['name'];short=name[4:]
        if short=='rear':continue
        file=partpath/(name+'.step')
        if short=='housing':
            file=data/'CAD'/(name[:4]+'one_piece.step')
            p['volume_mm3']+=json.loads((datalog/(name[:4]+'rear.json')).read_text())['volume_mm3']
        empty.append(dict(name=name,label=names[short],file=str(file.relative_to(data)),material=p['material'],
            color=p['color'],group=p['group'],count=p['n'],volume=p['volume_mm3'],xyz=p.get('translations_mm',[[0,0,0]])))
    manifest.write_text(json.dumps(empty,indent=1,ensure_ascii=False))
    return empty
def process(p,draw,make):
    s=cq.importers.importStep(str(data/p['file'])).val()
    assert len(s.Solids())==p['count'] and s.isValid(),p['name']
    name=p['name']
    if draw:
        small=len(p['xyz'])>1
        # Linear tolerance is passed in mm. The view is display-only.
        f=s.copy()
        v,t=f.tessellate(.004 if small else .019,.18 if small else .09)
        v=np.array([x.toTuple() for x in v],dtype='<f4');t=np.array(t,dtype='<i4')
        np.savez_compressed(root/'构建/mesh'/(name+'.npz'),v=v,f=t)
        print(name,len(v),len(t),flush=True)
    if make:
        color=cq.Color(*[int(p['color'][i:i+2],16)/255. for i in [1,3,5]])
        if len(p['xyz'])==1:return cq.Assembly(s,name=name,color=color)
        part=cq.Assembly(name=name+'_array')
        for i,loc in enumerate(p['xyz']):
            part.add(s,name=name+'_%03d'%(i+1),loc=cq.Location(V(*loc)),color=color)
        return part
def combined(draw,make):
    blocks={g:cq.Assembly(name=g.capitalize()) for g in ['socket','plug','ring']}
    a=parts()
    for d in a:
        p=process(d,draw and ((not 'update' in sys.argv) or d['name'] in sys.argv),make)
        if make:blocks[d['group']].add(p)
    if make:
        folder=data/'CAD'
        plug=cq.Assembly(name='J599_26FJ35PN')
        plug.add(blocks['plug']);plug.add(blocks['ring'])
        rec=blocks['socket']
        sep=cq.Assembly(name='J599_25_35_N')
        sep.add(rec);sep.add(plug,loc=cq.Location((0.,0.,18.)))
        for path,package in [('J599_20FJ35SN',rec),('J599_26FJ35PN',plug),('J599_pair',sep)]:
            dest=folder/(path+'.step')
            package.export(str(dest))
            print('export',path,dest.stat().st_size,flush=True)
def reread():
    a=json.loads(manifest.read_text())
    report={}
    for path,group in [('J599_20FJ35SN',{'socket'}),('J599_26FJ35PN',{'plug','ring'}),('J599_pair',{'socket','plug','ring'})]:
        dest=data/'CAD'/(path+'.step')
        obj=cq.importers.importStep(str(dest))
        solids=obj.solids().vals()
        expected=sum(d['count']*len(d['xyz']) for d in a if d['group'] in group)
        assert len(solids)==expected,(len(solids),expected)
        valid=all(s.isValid() for s in solids)
        ref=sum(d['volume']*len(d['xyz']) for d in a if d['group'] in group)
        # Exported instances are at the same rotations and volumes. Recheck all.
        value=sum(shapeProps(s)['volume_mm3'] for s in solids)
        err=value/ref-1
        print('read',path,valid,expected,value,err,flush=True)
        assert valid and abs(err)<1e-6
        report[path]=dict(expected=expected,solids=len(solids),volume_mm3=value,rel_error=err,valid=valid)
        (root/'验证/几何/总图回读.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
 if 'mesh' in sys.argv or 'cad' in sys.argv:combined('mesh' in sys.argv,'cad' in sys.argv)
 if 'read' in sys.argv:reread()

