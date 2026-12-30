"""Sample the existing wrist camera in a restored motion. No physics step.
Emit only unlabeled depth maps and calibration for the estimator.
Reference poses and the true traveling angle are decoded separately.
"""
from pathlib import Path
import os,sys,inspect,math
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 几何 import once
import 相机覆盖 as cam
def capture(model,trial,viewer,source,dest,motion,op):
    t=inspect.getsource(cam.run)
    t=once(t,"reg=read(r.with_name(r.name+'-meter')/'registration.json')",
         "reg=read(Path(os.environ['J35_REGISTRY'])/(r.name+'-meter')/'registration.json')")
    key=t[t.index("        meta=read(p.parent/'plan.json')"):t.index("            packet=log[")]
    t=once(t,key,'''        destination=root;destination.mkdir(exist_ok=True,parents=True)
        records={int(a['index']):a for a in table(p/'trace.csv.forces')}
        data=np.memmap(p/'trace.csv.poses','<f8','r').reshape(-1,31)
        log=np.memmap(p/'loom.f64','<f8','r').reshape(-1,240)
        out=[];info=records[turn]
        assert int(info['act'])==6
        t0=float(info['t0']);t1=float(info['t1'])
        # A 4 Hz optical snapshot series is independent of the actual
        # turn, pose, and exposure quality. Avoid angular unwrapping from
        # only a pair of ambiguous views on an eight-periodic object.
        times=[t0+.02,*np.arange(t0+.25,t1-.05,.25),t1-.02]
        for which,desired in enumerate(times):
            label=f'observation_{which:02d}';op=turn
''')
    t=once(t,'            for name,tile in optics.items():','            for name,tile in [(k,a)for k,a in optics.items()if k=="wrist"]:')
    t=once(t,'            for name,tile in [(k,a)for k,a in optics.items()if k=="wrist"]:', '            for name,tile in [(k,a)for k,a in optics.items()if k=="wrist"]:')
    # The diagnostic report on visibility, including masks, is kept apart
    # from the input files. Estimation accepts no such masks or timestamps.
    t=once(t,'(abs(xyz[:,2]+19.98)<.2)',"(abs(xyz[:,2]+(19.685 if r.name.startswith('TE')else 19.98))<.2)")
    t=once(t,'        report=dict(case=',"        report=dict(raster=sha(Path(raster)),case=")
    s=dict(vars(cam),turn=op,raster=__file__)
    exec(compile(t,'<optical-samples>','exec'),s)
    s['run'](model,trial,viewer,source,dest,[motion])
if __name__=='__main__':
    assert __debug__
    capture(*[Path(x).resolve()for x in sys.argv[1:7]],int(sys.argv[7]))
