"""从实体件清单构建带颜色 STEP、独立网格，以及各规格回读证据。"""
from 实体库 import *
from OCP.BRepMesh import BRepMesh_IncrementalMesh
import gc
def flange_plate():
    a=S['flange_width']/2;cap=S['flange_chamfer']
    pts=[(a-cap,a),(-a+cap,a),(-a,a-cap),(-a,-a+cap),(-a+cap,-a),(a-cap,-a),(a,-a+cap),(a,a-cap)]
    z=-S['flange_end'];w=S['flange_thickness']
    plate=cq.Workplane('XY',origin=(0,0,z)).polyline(pts).close().extrude(w).val()
    tools=[cyl(18.9,z-1,z+w+1)]
    pos=sum(S['flange_hole_pitch'])/4
    for i in [-1,1]:
        for j in [-1,1]:
            sl=cq.Workplane('XY',origin=(i*pos,j*pos,z-1)).slot2D(S['flange_slot_total'],S['flange_slot_width'],45*i*j).extrude(w+2).val()
            tools.append(sl)
    return plate.cut(*tools)
def mesh(s,p):
    n=p['name']
    if n in ('P26_housing','S20_housing'):chord,ang=.010,.090
    elif n=='P26_coupling_ring':chord,ang=.006,.062
    elif n in ('P26_rear_collar','P26_rear_stop','P26_snap_ring'):chord,ang=.002,.035
    elif n in ('P26_shield','P26_shield_ring','P26_mark','S20_red','S20_blue','S20_gasket','flange_plate'):chord,ang=.003,.06
    elif len(p['xyz'])>1:chord,ang=.002,.155
    else:chord,ang=.005,.140
    BRepMesh_IncrementalMesh(s.wrapped,chord,False,ang,False)
    v,t=s.tessellate(.4)
    v=np.asarray([x.toTuple()for x in v],dtype='<f4')
    t=np.asarray(t,dtype='<i4')
    np.savez_compressed(meshdir/(n+'.npz'),v=v,f=t)
    print(n,len(v),len(t),flush=True)
def source(p):
    v=loadp(data/p['file'])
    return checked(v,p['count'])
def package(p,shape):
    n=p['name']
    color=cq.Color(*[int(p['color'][i:i+2],16)/255. for i in (1,3,5)])
    if len(p['xyz'])==1:return cq.Assembly(shape,name=n,color=color)
    assembly=cq.Assembly(name=n+'_array')
    for i,loc in enumerate(p['xyz'],1):
        assembly.add(shape,name=f'{n}_{i:03}',loc=cq.Location(V(*loc)),color=color)
    return assembly
def make_step(code,parts,shapes):
    blocks={g:cq.Assembly(name=g.capitalize())for g in ('socket','plug','ring')}
    for p in parts:
        if code in p['mask']:blocks[p['group']].add(package(p,shapes[p['name']]))
    plug=cq.Assembly(name='J599_26FJ35PN_'+('128_pins' if code=='C' else 'no_pins'))
    plug.add(blocks['plug'])
    plug.add(blocks['ring'])
    rec=blocks['socket']
    title={'A':'J599 V5 - Unpopulated','B':'J599 V5 - Socket contacts','C':'J599 V5 - 128 pairs'}[code]
    sep=cq.Assembly(name=title)
    sep.add(rec)
    sep.add(plug,loc=cq.Location((0.,0.,18.)))
    paths=[(root/'总装'/(labels[code]+'.step'),sep)]
    if code!='B':paths.append((cad/('J599_26FJ35PN'+('_full'if code=='C'else'')+'.step'),plug))
    if code!='C':paths.append((cad/('J599_20FJ35SN'+('_full'if code=='B'else'')+'.step'),rec))
    if code=='B':
        kit=cq.Assembly(name='Optional_Socket_contacts_only')
        for p in parts:
            if p['mask']=='BC':kit.add(package(p,shapes[p['name']]))
        paths.append((data/'备选/S20_optional_contacts.step',kit))
    for path,a in paths:
        path.parent.mkdir(exist_ok=True,parents=True)
        a.export(str(path))
        print(path.name,path.stat().st_size,flush=True)
def reread(path,items):
    allsolids=cq.importers.importStep(str(path)).solids().vals()
    ref_n=sum(p['count']*len(p['xyz']) for p in items)
    ref_v=sum(p['volume']*len(p['xyz']) for p in items)
    ok=all(s.isValid()for s in allsolids)
    assert ok and len(allsolids)==ref_n,(ok,len(allsolids),ref_n)
    physical=[props(s)['volume_mm3']for s in allsolids]
    v=sum(physical)
    err=v/ref_v-1.
    assert min(physical)>0 and abs(err)<1.e-6,(min(physical),err)
    print(path.name,ok,len(allsolids),err,flush=True)
    return dict(valid=ok,expected_solids=ref_n,solids=len(allsolids),expected_volume_mm3=ref_v,volume_mm3=v,rel_error=err,sha256=sha(path))
def check(parts):
    rows={}
    checks=[]
    for code in 'ABC':
        items=[p for p in parts if code in p['mask']]
        checks.append((root/'总装'/(labels[code]+'.step'),items))
        if code!='B':checks.append((cad/('J599_26FJ35PN'+('_full' if code=='C' else '')+'.step'),[p for p in items if p['group']!='socket']))
        if code!='C':checks.append((cad/('J599_20FJ35SN'+('_full' if code=='B' else '')+'.step'),[p for p in items if p['group']=='socket']))
    checks.append((data/'备选/S20_optional_contacts.step',[p for p in parts if p['mask']=='BC']))
    for f,items in checks:
        rows[f.stem]=reread(f,items)
        dump(report/'总图回读.json',rows)
        gc.collect()
def main():
    parts=family()
    tasks=sys.argv[1:]or ['mesh','step','read']
    if 'step' in tasks:
        shapes={p['name']:source(p) for p in parts}
        for code in 'ABC':make_step(code,parts,shapes)
        del shapes
        gc.collect()
    if 'mesh' in tasks:
        for p in sorted(parts,key=lambda p:0 if p['name'].startswith('P26_')else 1):
            if any(x.startswith(('P26','S20'))for x in tasks)and p['name'] not in tasks:continue
            mesh(source(p),p)
        mesh(flange_plate(),dict(name='flange_plate',xyz=[[0,0,0]]))
    if 'read'in tasks:check(parts)
if __name__=='__main__':main()
