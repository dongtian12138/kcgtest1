"""Recover only the original camera renderer inputs at a grasp boundary.
The estimator, in a different module, receives only calibrated depth maps.
The camera is the installed wrist and lab pair, with their real occluders."""
from 进度 import *
import ctypes as ct,mujoco as mj,struct
scene='P73'
def read_state(trial,f,j):
    with f.open('rb') as stream:
        def integer():return struct.unpack('<i',stream.read(4))[0]
        assert integer()==0x4c425236 and integer()==int(j) and integer()==7680
        active=[]
        for name in ['live','arm']:
            m=mj.MjModel.from_binary_path(str(trial/'start'/(name+'.mjb')))
            d=mj.MjData(m)
            size=integer();assert size==mj.mj_stateSize(m,mj.mjtState.mjSTATE_INTEGRATION)
            fields=np.frombuffer(stream.read(8*size),dtype='<f8').copy()
            mj.mj_setState(m,d,fields,mj.mjtState.mjSTATE_INTEGRATION);mj.mj_kinematics(m,d)
            active.append((m,d))
        wire=np.frombuffer(stream.read(8*1280),dtype='<f8').copy()
    assert wire[22]==394550. and wire[40]==32 and wire[54]>0
    return active[0],wire
def one(v,t,j,sub=None):
    p,g,o=paths(v,t);m=cmodel(scene)
    f=p/'finish'/f'trajectory.csv.at_{j}' if sub is None else D/v/sub/'记录'/f'trace.csv.at_{j}'
    ident=f.relative_to(D).as_posix()
    dest=D/scene/'初握相机'/(v+'-'+t+'-'+str(j)+'-'+sha(f)[:10])
    if (dest/'来源.json').exists():
        assert read(dest/'来源.json')['stamp']==sha(f)
        return
    if not dest.exists():dest.mkdir(parents=True)
    note=read(p/'pickup/prefix.json')['request']
    cfg=read(m/'finish/protocol.json')
    sys.path[:0]=[str(m/'finish'),str(m)]
    from twin import sensor
    for s in cfg['inputs'].values():sensor.blocks[s['tag']]=tuple(s['camera'])
    import 光学接口 as optical
    (model,data),wire=read_state(p,f,j)
    so,=list((m/'bin').glob('continuous-*.so'))
    assert sha(so)==spec(scene)['compiled'][so.name]
    for k in ('finish/光学接口.py','data/grasp.xml','twin/rays.py','twin/harness.py'):
        assert sha(m/k)==sha(cmodel(v)/k)
    objects=optical.install(so,model,p,dest)
    def ptr(seq):return seq.ctypes.data_as(ct.POINTER(ct.c_double))
    angle=objects[-1](ptr(data.qpos),ptr(data.mocap_pos),ptr(data.mocap_quat),ptr(wire),int(j),float(data.time))
    packet=dest/f'band_{j}.npz'
    assert packet.is_file() and not(dest/'band.error').exists()
    write(dest/'来源.json',dict(version=v,trial=t,action=j,station=ident,stamp=sha(f),optics=sha(m/'finish/光学接口.py'),
         scene=sha(p/'input.json'),condition=note['condition'],acquisition=sha(packet),source=sha(Path(__file__)),
         empty=sha(p/'pickup/depth.npz'),generated=True,simulation_only=True,control=False))
    print(v,t,j,round(angle,3),packet.stat().st_size,flush=True)
def run():
    m=cmodel(scene);os.chdir(m)
    one('P73','C_L15',13)
    for j in [28,43]:one('P73','C_L15',j,'试段/guided_feed/C_L15_13_43')
    one('P73','C_L15',58,'同抓/guided_feed/rising_feed/C_L15_43_63')
    one('P73','C_L15',73,'同抓/guided_feed+rising_feed/purchase_ramp/C_L15_58_73')
    for v,i in [('P73',1),('P72',3),('P69',5),('P73',7),('P70',9),('P70',11),('P69',13),('P69',17),('P72',19)]:
        one(v,'C_L%02d'%i,13)
if __name__=='__main__':assert __debug__;run()
