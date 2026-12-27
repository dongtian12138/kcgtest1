"""Check the archived TE / J35 M2 model. No robot or controller is loaded."""
from pathlib import Path
import hashlib,json,zipfile,sys,os
import numpy as np
base=Path(__file__).resolve().parent
model=base/'model'
def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()
def geometry():
    meta=json.loads((model/'data/source.json').read_text())
    with np.load(model/'data/connector.npz',allow_pickle=False) as a:
        for name,dim in meta['objects'].items():
            v=a[name+'_v'];t=a[name+'_f']
            assert v.shape==(dim['vertices'],3) and t.shape==(dim['faces'],3)
            assert np.isfinite(v).all() and t.min()>=0 and t.max()<len(v)
        assert a['keys'].shape==(63,3)
    pts=json.loads((model/'data/contacts.json').read_text())['axis_positions']
    assert len(pts)==len(set(map(tuple,pts)))==128
    for f in (base/'CAD').glob('*.FCStd'):
        with zipfile.ZipFile(f)as z:assert z.testzip() is None and 'Document.xml' in z.namelist()
    b=model/'finish/socket.bin'
    assert digest(b)==meta['thread_pair_sha256']
    for name,sha in meta['raw_contact_headers'].items():assert digest(model/'finish'/name)==sha
    with b.open('rb') as f:
        for n0,m0 in ((1887,3618),(112592,224671)):
            n,m=map(int,np.fromfile(f,'<i4',2))
            assert (n,m)==(n0,m0)
            v=np.fromfile(f,'<f8',n*3).reshape(-1,3)
            t=np.fromfile(f,'<i4',m*3).reshape(-1,3)
            assert np.isfinite(v).all() and t.min()>=0 and t.max()<len(v)
        assert not f.read()
    print('TE D38999 / J35 M2: geometry, 128 contact positions and both thread meshes OK.')
def gauge():
    import ctypes as ct,subprocess as sp,tempfile,mujoco as mj
    root=Path(mj.__file__).resolve().parent
    so=root/('libmujoco.so.'+mj.__version__)
    if not so.exists():raise RuntimeError('Use the Linux MuJoCo wheel with C++ headers')
    P=ct.c_void_p
    with tempfile.TemporaryDirectory(prefix='j35-fixture-') as d:
        dest=Path(d)/'probe.so'
        sp.run([os.environ.get('CXX','g++'),'-std=c++17','-ffp-contract=off','-O3','-fPIC','-shared',
            '-I'+str(model/'finish'),'-I'+str(model/'physics'),'-I'+str(root/'include'),str(base/'checks/impact.cpp'),
            str(base/'checks/contact_check.cpp'),str(so),'-Wl,-rpath,'+str(root),'-o',str(dest)],check=True)
        dll=ct.CDLL(str(dest))
        native=dll.verify_parts;native.argtypes=[P,P,P];native.restype=ct.c_int
        pair=mj.MjModel.from_xml_path(str(model/'data/connector.xml'))
        assert pair.nq==9 and pair.ngeom==93 and pair.nu==0
        assert pair.joint('play').qposadr[0]==7 and pair.joint('spin').qposadr[0]==8
        for z in (0.,.52,-.52):
            data=mj.MjData(pair);data.qpos[7]=z;out=np.zeros(4)
            status=native(pair._address,data._address,out.ctypes.data)
            assert status==0 and out[0]>0 and out[1]==(16 if z else 0) and out[2]>0 and out[3]>0,(status,out)
        m=mj.MjModel.from_xml_path(str(base/'checks/impact.xml'));d=mj.MjData(m)
        assert m.nq==1 and m.nv==1 and abs(m.body_mass[1]-pair.body('ring').mass[0])<1e-12
        impact=dll.impact;impact.argtypes=[P,P,ct.c_char_p,ct.c_int,ct.c_int,P,P,P,ct.c_char_p];impact.restype=ct.c_int
        a=np.array([[180.,0.,3.75,0.,0.],[180.30,-.15,63.75,.08,-.04]],dtype='<f8')
        q=np.array([[7680.,30.,.0004]],dtype='<f8')
        x=np.zeros((len(a),20));e=ct.create_string_buffer(512)
        if impact(m._address,d._address,os.fsencode(model/'finish/socket.bin'),len(a),len(q),a.ctypes.data,q.ctypes.data,x.ctypes.data,e):
            raise RuntimeError(e.value.decode())
        assert np.isfinite(x).all() and not x[:,8:10].any() and min(x[:,10])>0 and max(x[:,16])<1.e-7
        print('TE D38999 / J35 M2: 93 geoms, shoulder and insert probes, two free-ring impacts OK.')
if __name__=='__main__':
    geometry()
    if '--mujoco' in sys.argv:gauge()
