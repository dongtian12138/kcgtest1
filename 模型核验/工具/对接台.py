"""Paired validation of mated shell motion with and without pin contact forces."""
from 检具接口 import *
import argparse,shutil,math,re,xml.etree.ElementTree as ET
here=Path(__file__).resolve().parent
cols='time phase target spin speed depth play push torque pawl thread thrust Npawl Nthread Nthrust Nstop Nband Nbore Nclip Nseal Zthread Zthrust Zpawl Zband Zbore Zclip Zseal Zstop min_gap wrench_err post_speed'.split()
def extract():
    # Reuse the exact working contacts, changing names of indices only for the reduced rig.
    text=(M/'physics/coupling.hpp').read_text().split('inline void advance(')[0]+'}\n'
    assert text.count('m->nq!=30')==1
    text=text.replace('m->nq!=30','m->nq!=3').replace('d->qpos[28]','d->qpos[1]').replace('d->qpos[29]','d->qpos[2]')
    s=(M/'finish/plant.hpp').read_text()
    a=s[s.index('namespace mating {'):s.index('    Topology sys;')].replace('using namespace held;','using std::max;using std::min;using std::abs;')
    a=a.replace("    separating::Cylinder filter;","")
    a+='    struct { double dt; } sys;\n'
    a+=s[s.index('    Pose sock,'):s.index('    Plant(mjModel*')]
    a+=s[s.index('    // Supply both tangent'):s.index('    void step(double supported')]
    a=a.replace('d->qpos[28]','d->qpos[1]').replace('d->qpos[29]','d->qpos[2]')
    return text+'\n#include "surface.hpp"\n#include "insert_load.hpp"\n#include <fstream>\n'+a+'\n};\n}\n'
def build():
    TEMP.mkdir(exist_ok=True,parents=True)
    x=TEMP/'contact_copy.hpp'
    x.write_text(extract())
    sdk=Path(mj.__file__).parent;dll=TEMP/'coupled.so'
    sp.run(['g++','-std=c++17','-O3','-fPIC','-shared','-march=native','-ffp-contract=off','-I'+str(sdk/'include'),'-I'+str(TEMP),'-I'+str(M/'physics'),'-I'+str(M/'finish'),'-I'+str(M/'control'),here/'对接台.cpp',sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),'-o',dll],check=True)
    print('derived header',sha(x))
def model(hz):
    doc=ET.parse(M/'data/grasp.xml')
    plug=doc.find('.//body[@name="instrumented_tool"]')
    ring=plug.find('body[@name="ring"]')
    get=lambda e:ET.tostring(e,encoding='unicode')
    return mj.MjModel.from_xml_string(f"""<mujoco>
<compiler angle="radian" autolimits="true"/>
{get(doc.find('option')).replace('0.0005208333333333333',repr(1./hz))}
<worldbody>
<geom name="wall0" type="sphere" size="1" conaffinity="0" contype="0"/>
<body name="instrumented_tool">{get(plug.find('inertial'))}
<joint name="axial" type="slide" axis="0 0 1"/>
<geom name="pilot" type="sphere" size="1" conaffinity="0" contype="0"/>
<geom name="thread_bound" type="sphere" size="1" conaffinity="0" contype="0"/>
<body name="ring" quat="{ring.get('quat')}">{get(ring.find('inertial'))}
{get(ring.find('joint[@name="play"]'))}
{get(ring.find('joint[@name="spin"]'))}
<geom name="nut_bound" type="sphere" size="1" conaffinity="0" contype="0"/>
</body></body></worldbody></mujoco>""")
def run(tag,mask,rate,feed,theta,hz,stiff,damp,cap,pull):
    assert tag.replace('-','_').isidentifier() and mask in [9,15,1,7]
    assert shutil.disk_usage(TEMP).free>310*2**30
    dll=TEMP/'coupled.so'
    assert extract()==(TEMP/'contact_copy.hpp').read_text() and dll.stat().st_mtime>=(here/'对接台.cpp').stat().st_mtime
    op=ct.CDLL(str(dll)).run_pair
    op.argtypes=[ct.c_void_p]*2+[ct.c_char_p,ct.c_void_p,ct.c_char_p,ct.c_char_p];op.restype=ct.c_int
    m=model(hz);assert abs(m.opt.timestep-1/hz)<1e-15 and m.nq==3
    d=mj.MjData(m);q=np.array([mask,rate,feed,theta,stiff,damp,cap,pull],dtype='d');msg=ct.create_string_buffer(512)
    name=TEMP/(tag+'.f64')
    assert not name.exists()
    status=op(m._address,d._address,os.fsencode(M/'finish/socket.bin'),q.ctypes.data,os.fsencode(name),msg)
    record=dict(code=status,why=msg.value.decode(),settings=q.tolist(),hz=hz,compiled=sha(dll),contact=sha(TEMP/'contact_copy.hpp'),raw=sha(name),count=name.stat().st_size//(8*len(cols)))
    (TEMP/(tag+'.json')).write_text(json.dumps(record,indent=1,ensure_ascii=False))
    print(record)
    assert status==0,msg.value
if __name__=='__main__':
    import shutil
    parser=argparse.ArgumentParser()
    parser.add_argument('tag');parser.add_argument('--hz',type=int,default=7680);parser.add_argument('--mask',type=int,default=9)
    for k,v in [('rate',30.),('feed',2.),('theta',0.),('stiff',10.),('damp',.022),('cap',1.2),('pull',2.)]:parser.add_argument('--'+k,type=float,default=v)
    op=parser.parse_args()
    if op.tag=='build':build()
    else:run(**vars(op))
