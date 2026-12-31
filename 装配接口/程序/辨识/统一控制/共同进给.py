"""Cost of reaching shared depths. These are not success tests. The
independent physical depth trace is never fed into the controller."""
from pathlib import Path
import sys,csv,hashlib
import numpy as np
from 比对实参 import write,read,report,sha,canonical
def data(p,width):
    return np.memmap(p,'<f8',mode='r',shape=(p.stat().st_size//(width*8),width))
def binary(x):return hashlib.sha256(x.tobytes(order='C')).hexdigest()
def facts(f,tag,ver):
    m=f.with_name(tag+'-meter');req=f/'finish/request.json';x0=f/'finish/m2_steps.f64';force=m/'2.f64'
    if not all(t.exists()for t in [req,x0,force])or min(x0.stat().st_size,force.stat().st_size)<4096:return
    h,q=data(x0,18),data(force,22);n=min(len(h),len(q))
    points=[]
    # Restrict to completed, aligned samples. One pending file buffer may
    # lag another during the live run. No trimming is used in the full check.
    if (f/'manifest.json').is_file():assert len(h)==len(q)
    for D in [10.,12.,14.,14.5,14.85,15.0114]:
        hit=np.flatnonzero(h[:n,16]>=D)
        if not len(hit):continue
        stop=int(hit[0])+1;rows=q[:stop]
        fixed=np.flatnonzero(rows[:,[21,15,9]].max(1)>0)
        x=rows[:,[19,13,7]]
        # If any flange load occurs, retain the connector-only values but
        # forbid comparing them as net finger force values.
        y=np.vstack([np.zeros((1,3)),x.cumsum(0)]);avg=(y[768:]-y[:-768])/768.
        risk=np.count_nonzero(x.max(1)>30.)
        points.append(dict(depth_mm=D,samples=stop,seconds=stop/7680.,elapsed=float(rows[-1,0]),
              max_N=x.max(0).tolist(),concurrent_peak_N=x[int(x.max(1).argmax())].tolist(),
              average_100ms_peak_N=avg.max(0).tolist(),connector_Ns=(y[-1]/7680.).tolist(),
              reference_exceeded_s=float(risk/7680.),flange_samples=len(fixed)))
    if not points:return
    end=points[-1]['samples'];cfg=read(f/'input.json')
    # Only use prior-time data for the interval through the crossing.
    prefix=hashlib.sha256()
    for off in range(0,end,20000):prefix.update(q[off:min(off+20000,end)].tobytes())
    return dict(tag=tag,version=ver,record=sha(f/'input.json'),first_depth_mm=float(h[0,16]),
          request=sha(req),control=canonical({k:cfg['settings'][k]for k in ('seek','turn')}),intervals=points,
          start='first finish step, including final compliant approach',source=sha(Path(__file__)),steps=end,force=prefix.hexdigest(),
          physical_only=True,scored=False)
def collect(u,ver,tag):
    p=u/ver/'新策略/联试整程/整程'/tag;result=facts(p,tag,ver)
    if result:
        write(report/ver/'同深度'/(tag+'.json'),result)
        print(ver,tag,[(w['depth_mm'],round(w['seconds'],2),round(max(w['max_N']),2),round(max(w['average_100ms_peak_N']),2),w['flange_samples'])for w in result['intervals']])
if __name__=='__main__':
    assert __debug__
    u=Path(sys.argv[1])
    if len(sys.argv)==4:collect(u,*sys.argv[2:])
    else:
        for label in ['V7','V8']:
            for name in ['A_L01','A_L05','A_L09']:collect(u,label,name)
