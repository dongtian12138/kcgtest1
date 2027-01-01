from pathlib import Path
import hashlib,os,tempfile,subprocess as sp,json,ctypes as ct,sys
import numpy as np,xml.etree.ElementTree as ET
import mujoco as mj
if mj.__version__!='3.3.7':raise RuntimeError('Use MuJoCo 3.3.7')
sdk=Path(mj.__file__).resolve().parent
def read(f):return json.loads(f.read_text())
def build(d,axial,cycle=False,isolated=False):
    nq=3 if axial else 9
    origins=read(d/'model_provenance.json')
    size=origins['source_nq']
    assert size in (24,30)
    if size==30:assert origins['registered_L']['unmodified_128_pair_check']
    with tempfile.TemporaryDirectory()as scratch:
        td=Path(scratch)
        header=d/'finish/plant.hpp';s=header.read_text()
        # Reuse these functions byte-for-byte. Only error reporting indexes
        # change in contact(), since play and spin are now dofs 1 and 2.
        added=s[s.index('    Pose sock,'):s.index('    Plant(mjModel*')]
        added+=s[s.index('    void add(Group g'):s.index('    void step(')]
        assert all(added.count('void '+name+'(')==1 for name in ['add','detail','solve','contact'])
        added=added.replace(f'd->qpos[{size-2}]','d->qpos[m->nq-2]').replace(f'd->qpos[{size-1}]','d->qpos[m->nq-1]')
        if size==30:
            # No finger assembly belongs to this independent jig. There is
            # therefore no hand/flange pair to compact before the solve.
            assert added.count('void solve(bool compact)')==1
        (td/'production.inc').write_text(added)
        for p in (d/'physics').glob('*.hpp'):
            (td/p.name).symlink_to(p)
        # Quoted includes prefer the local directory. Make actual copies of
        # files that include the coupling header before compiling.
        for f in [*list((d/'physics').glob('*.cpp')),d/'physics/contact.hpp']:
            if (td/f.name).is_symlink():(td/f.name).unlink()
            (td/f.name).write_bytes(f.read_bytes())
        so=td/'bench.so'
        sp.run(['g++','-O3','-std=c++17','-ffp-contract=off','-march=native','-fPIC','-shared', '-fno-gnu-unique','-Wl,-Bsymbolic',
            *(['-DJ35_L_SOURCE=1']if size==30 else []),str(Path(__file__).with_name('连续求解.cpp')),
            '-I'+str(td),'-I'+str(d/'finish'),'-I'+str(d/'control'),'-I'+str(sdk/'include'),
            str(sdk/'libmujoco.so.3.3.7'),'-Wl,-rpath,'+str(sdk),'-o',str(so)],check=True)
        lib=ct.CDLL(str(so))
    if isolated:
        f=lib.bare
        f.restype=ct.c_int;f.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_char_p]
        return f
    f=lib.full_turn if cycle else lib.operate
    f.restype=ct.c_int;f.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_char_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_char_p]
    if cycle:f.argtypes=list(f.argtypes)+[ct.c_void_p]
    return f
def bench(folder,axial,isolated=False):
    src=ET.parse(folder/'data/grasp.xml').getroot()
    root=ET.Element('mujoco')
    for k in ['compiler','option']:root.append(src.find(k))
    if src.find('size')is not None:root.append(src.find('size'))
    if axial:
        w=ET.SubElement(root,'worldbody')
        def contact(b,name):
            # Identifiers for manually evaluated surfaces only. No collision mask.
            ET.SubElement(b,'geom',name=name,type='sphere',size='1',contype='0',conaffinity='0',mass='0')
        if not isolated:contact(w,'wall0')
        a=ET.SubElement(w,'body',name='instrumented_tool')
        if not isolated:ET.SubElement(a,'joint',type='slide',axis='0 0 1',name='core')
        orig=src.find('.//body[@name="instrumented_tool"]')
        a.append(orig.find('inertial'))
        for key in ('pilot','thread_bound'):contact(a,key)
        ring=orig.find('./body[@name="ring"]');b=ET.SubElement(a,'body',**ring.attrib)
        b.append(ring.find('inertial'))
        for j in ring.findall('./joint'):b.append(j)
        contact(b,'nut_bound')
    else:
        root.append(src.find('default'))
        meshes=ET.SubElement(root,'asset');w=ET.SubElement(root,'worldbody')
        for name in ('socket','instrumented_tool'):
            b=src.find('./worldbody/body[@name="'+name+'"]')
            b.set('pos','0 0 0');b.set('quat','1 0 0 0')
            w.append(b)
            for g in b.findall('.//geom'):
                meshes.append(src.find('./asset/mesh[@name="'+g.attrib['mesh']+'"]'))
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    assert m.nq==(2 if isolated else 3 if axial else 9) and m.nv==(2 if isolated else 3 if axial else 8) and m.nu==0 and m.joint('spin').qposadr[0]==m.nq-1
    for j in range(m.ngeom):
        if m.geom(j).name.startswith(('wall','key','pilot')):
            m.geom_friction[j,0]=.32
            m.geom_solref[j,0]=.0012
            m.geom_solimp[j,:2]=[.998,.9999]
    return m
