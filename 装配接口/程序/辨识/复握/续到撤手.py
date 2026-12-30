"""Pilot from a logged turn, re-running the controller to a genuine hand
withdrawal. No score is attached to a checkpoint episode. Cross-check
the two recorded responses and the below-threshold retention history."""
from pathlib import Path
import sys,os,json,hashlib,shutil,csv
import numpy as np
import mujoco as mj
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'并行'),str(here.parents[1])]
from 整程 import read,sha,base
from 同起点 import table,digest
from 几何 import once
def run(model,record,dst,at):
    assert sha(record/'start/live.mjb')==read(record/'manifest.json')['start/live.mjb']
    assert read(model.parent/'build.json')['baseline']==sha(model/'model_provenance.json')
    assert read(model/'model_provenance.json')['registered_L']['policy']=='L'
    if shutil.disk_usage(model).free<310*2**30:raise OSError('reserve')
    sys.path[:0]=[str(model/'finish'),str(model)]
    from native import build
    from twin import sensor
    from 光学接口 import install
    config=read(model/'finish/protocol.json')
    for c in config['inputs'].values():sensor.blocks[c['tag']]=tuple(c['camera'])
    job=build();print('pilot',record.name,at,sha(job)[:10],flush=True)
    dst.mkdir(parents=True)
    lib=base/'程序/峰段复核.py'
    text=once(lib.read_text(),'    rc=screw(m._address','''    from 光学接口 import install
    camera=install(so,m,trial,path/'camera')
    rc=screw(m._address''')
    text=once(text,"    if rc and msg.value!=b'rotation exhausted':raise ValueError(msg.value)",
             "    if rc and not msg.value:raise ValueError('missing reason')")
    text=once(text,"    (path/'run.json').write_text(","    np.savetxt(path/'motion.csv',result,delimiter=',')\n    (path/'run.json').write_text(")
    context=dict(__file__=str(lib),__name__='diagnostic')
    exec(compile(text,str(lib),'exec'),context)
    os.environ.update(J35_WINDOW_THREAD='1',J35_BEARING_LOG=str(dst/'bearing.f64'))
    for x in ('PYTHONPATH','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_REPLAY_END','F_ORBIT_LEDGER','J35_LESS_SUPPORT'):os.environ.pop(x,None)
    if (record/'orbit.json').exists():os.environ['F_ORBIT_LEDGER']=str(dst/'orbit.f64')
    context['run'](model,record,dst,at,4,job)
    print(read(dst/'run.json'),flush=True)
    assert not read(dst/'run.json')['warnings']
    receipt=dict(case=record.name,station=at,source=sha(record/'manifest.json'),code=sha(Path(__file__)),
        build=sha(model.parent/'build.json'),lib=sha(job),scored=False)
    (dst/'receipt.json').write_text(json.dumps(receipt,indent=1)+'\n')
if __name__=='__main__':
    assert __debug__
    run(*[Path(p).resolve()for p in sys.argv[1:4]],int(sys.argv[4]))
