"""Reconstruct the original two mounted-depth observations at a cleared,
unloaded rim-search boundary. Geometry is used only by the renderer.
The saved frames alone are passed through the published estimator."""
from 外环离线观测 import state,load,img
from 进度 import *
from 扇区测量复查 import valid
import mujoco as mj, ctypes as ct
def survey(v,t,source,j):
    m=cmodel(v);lock=spec(v);p,g,o=paths(v,t)
    args=load(v)
    sys.path[:0]=[str(m/'finish'),str(m)]
    import 光学接口 as backend
    import 外环角观测 as measure
    assert sha(Path(backend.__file__))==lock['assembly']['finish/光学接口.py']
    assert sha(Path(measure.__file__))==lock['assembly']['finish/外环角观测.py']
    folder=D/v/source;doc=read(folder/'登记.json')
    assert doc['case']==t and not doc['scored']
    assert doc['inputs']['start/live.mjb']==sha(p/'start/live.mjb')
    checkpoint=folder/'记录'/('trace.csv.recover_'+str(j));prior=read(o/'登记.json')
    mjm=mj.MjModel.from_binary_path(str(p/'start/live.mjb'))
    action,d,line=state(mjm,checkpoint)
    assert action==j and (line[91]==1.)==(prior['lab']=='轨道')
    files=[m/'bin'/k for k in lock['compiled']if k.startswith('continuous-')];lib,=files
    root=D/v/'技术预检'/t/str(j)
    assert not (root/'band.jsonl').exists()
    native=backend.install(lib,mjm,p,root)
    addr=lambda x:x.ctypes.data_as(ct.POINTER(ct.c_double))
    angle=native[-1](addr(d.qpos),addr(d.mocap_pos),addr(d.mocap_quat),addr(line),j,d.time)
    assert not(root/'band.error').exists()
    shot=read(root/'band.jsonl')
    file=root/f'band_{j}.npz';view={name:img(file,name)for name in ['wrist','fixed']}
    empty=img(p/'pickup/depth.npz','fixture')
    noise=read(m/'finish/protocol.json')['inputs'][prior['quality']]['camera'][0]
    measured=measure.infer(empty,view,*args,noise=float(noise))
    assert measured==shot['measurement'] and shot['valid']==valid(measured,float(noise))
    assert angle==(measured['phase'] if shot['valid']else -1.)
    write(O/v/'重握观测'/f'{t}_{j}.json',dict(v=v,t=t,location=j,from_tray=False,scored=False,
        renderer=sha(Path(backend.__file__)),estimator=sha(Path(measure.__file__)),test=sha(Path(__file__)),
        checkpoint=sha(checkpoint),time_s=d.time,image=sha(file),valid=shot['valid'],data=measured,cost_s=shot['cost_s']))
    print(v,t,j,angle,shot['valid'],float(shot['cost_s']))
if __name__=='__main__':assert __debug__;survey(*sys.argv[1:4],int(sys.argv[4]))
