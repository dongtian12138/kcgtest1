"""Verify the model swap against the original L source (without changing it).
Mutable model inputs are exhaustively listed; every other reference is
required to have exactly the registered digest. XML hand and drive arrays
are compared on the two compiled MuJoCo models as well.
"""
import os,sys,json,csv,collections,hashlib,shutil,argparse,xml.etree.ElementTree as xml
from pathlib import Path
import numpy as np,mujoco as mj
from 整程 import sha,read,base,setup
def check(project,model,k):
    sys.path.insert(0,str(project/'辨识'))
    import 运行 as record
    s=record.setup()
    ref=record.names(s);new=record.names(model)
    tag=setup(project,model,k,'01')
    meta=read(model/'model_provenance.json')
    assert bool(meta.get('optical_shell'))==(k!='TE')
    assert meta['registered_L']['unmodified_128_pair_check']
    assert meta['registered_L']['active_pairs']==(0 if k in ('A','B')else 128)
    assert meta['registered_L']['profile']==sha(project/'条件/协议.json')
    assert 'rib_intersection'not in meta and 'refined_digits'not in meta
    assert meta['tail_contact']['teeth']==44
    allowed={
        'data/grasp.xml','data/surfaces.npz','physics/geometry_data.hpp','physics/mate_tables.hpp','physics/coupling.hpp',
        'finish/socket.bin','finish/plant.hpp','finish/crossing.hpp','finish/surface.hpp','finish/insert_load.hpp','finish/early.cpp',
        'physics/empty.hpp','physics/contact.hpp','physics/extra.hpp','physics/bars.hpp','physics/audit.hpp',
        'physics/insert.cpp','physics/transit.cpp','physics/tail.hpp','physics/rod.hpp','twin/clearance.py','twin/dynamics.py',
        'twin/inhand.py','twin/sequence.py','twin/tray.py','inspection.py','finish/station.hpp','physics/digit_meter.hpp'}
    changed={n for n in ref if new.get(n)!=ref[n]}
    assert changed<=allowed,(k,changed-allowed)
    extras=set(new)-set(ref);assert extras<=allowed|{'model_provenance.json'},extras
    for n in ('control','branch','challenge'):
        assert all(new[v]==ref[v]for v in ref if v.startswith(n+'/'))
    before,after=[xml.parse(p/'data/grasp.xml')for p in [s,model]]
    def sem(x):
        return x.tag,sorted(x.attrib.items()),[sem(y)for y in x]
    fingers=[]
    for a in before.findall('.//geom'):
        name=a.get('name','')
        if name[:2]not in ('f1','f2','f3'):continue
        b=after.find(f'.//geom[@name="{name}"]');assert sem(a)==sem(b)
        mesh=a.get('mesh')
        if mesh:assert all(sem(doc.find(f'.//mesh[@name="{mesh}"]'))==sem(before.find(f'.//mesh[@name="{mesh}"]'))for doc in (before,after))
        fingers.append(name)
    assert len(fingers)==111
    # Three real return rods are identical. The J599-only fourth
    # mathematical tendon has no hand joints: it is the sleeve friction row.
    orig=before.find('tendon'); changed_t=after.find('tendon')
    assert len(orig)==3
    assert [sem(t) for t in orig]==[sem(t)for t in list(changed_t)[:3]]
    extra=changed_t[3:]
    if k=='TE':assert not extra
    else:
        assert len(extra)==1 and sem(extra[0])==sem(xml.fromstring('<fixed name="j599_face_phase"><joint joint="spin" coef="1"/></fixed>'))
    for name in ['sensor','actuator','equality','option']:
        assert sem(before.find(name))==sem(after.find(name))
    m,b=[mj.MjModel.from_xml_path(str(d/'data/grasp.xml'))for d in (s,model)]
    assert m.nq==b.nq==30 and m.nbody==b.nbody
    arrays=['actuator_gainprm','actuator_biasprm','actuator_ctrlrange','eq_data','dof_armature','dof_damping','dof_frictionloss','jnt_range']
    for a in arrays:assert np.array_equal(getattr(m,a),getattr(b,a)),a
    inertial=['body_inertia','body_ipos','body_iquat','body_mass','body_pos','body_quat']
    keep=[j for j in range(m.nbody)if m.body(j).name not in ('instrumented_tool','ring','socket')]
    for a in inertial:assert np.array_equal(getattr(m,a)[keep],getattr(b,a)[keep]),a
    assert sha(model/'data/kit.json')==sha(s/'data/kit.json')
    new_shapes=0
    with np.load(s/'data/surfaces.npz',allow_pickle=False)as old,np.load(model/'data/surfaces.npz',allow_pickle=False)as data:
        for n in old.files:
            if n.startswith(('finger_','link_')):
                assert np.array_equal(old[n],data[n]);new_shapes+=1
    assert new_shapes>=26
    return dict(model=meta['target'],registration=meta['registered_L'],model_sha=tag['model'],files=len(ref),unchanged=len(ref)-len(changed),
        hand_tendons=len(orig),additional_sleeve_tendons=len(extra),original_control=tag['controller'],original_sequence=tag['sequence'],original_score=tag['evaluator'],
        original_sensors=sha(s/'twin/sensor.py'),original_orbit=sha(s/'physics/orbit.hpp'),original_kit=sha(s/'data/kit.json'),
        dimensions=[m.nq,m.nv,m.nu],finger_geometry=len(fingers),unchanged_hand_arm_arrays=inertial+arrays,
        unchanged_hand_arm_surfaces=new_shapes,compiled_geometry=b.ngeom,
        updated={n:dict(previous=ref.get(n),current=new.get(n))for n in sorted(changed|extras)},
        hold_fixture_reference=meta.get('optical_shell'),config=sha(model/'data/wiring.json'))
def verify(L,models,out):
    rows={}
    for v in ('C','TE','A','B'):
        rows[v]=check(L,models/v/'模型',v)
        print(v,rows[v]['unchanged'],rows[v]['compiled_geometry'],rows[v]['finger_geometry'],flush=True)
    for k in ('original_control','original_sequence','original_score','original_orbit','original_kit','original_sensors','config'):
        assert len({q[k]for q in rows.values()})==1
    x=read(L/'辨识/登记.json')['项目'];assert len(set(map(tuple,x)))==len(x)==32
    item=dict(algorithm='L 差压复证',source_check=sha(L/'辨识/运行.py'),protocol=sha(L/'条件/协议.json'),environments=['地面','轨道'],
        cases=x,case_count=len(x),models=rows,program=sha(Path(__file__)))
    out.parent.mkdir(exist_ok=True,parents=True)
    if out.exists():assert read(out)==item
    else:out.write_text(json.dumps(item,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser(description=__doc__)
    for s in ('project','models','output'):p.add_argument(s,type=Path)
    a=p.parse_args();verify(a.project.resolve(),a.models.resolve(),a.output.resolve())
