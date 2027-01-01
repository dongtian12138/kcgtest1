"""Negative-only gap screen. This frontend accepts optical depth and
reported camera matrices. It has no mechanical pose, result, or contact flags.
A small gap is inconclusive; a clear positive gap contradicts seating.
"""
from pathlib import Path
import json,sys,hashlib,math
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from 后环测高 import points,measure
import json,hashlib
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()

def scan(empty,observed,center,fit_rim,profile,h):
    rear,stop,radius,plate,local=profile
    opt={}
    m=measure(empty,observed,center,rear,fit_rim,opt)
    if m['gap_estimate_mm']is None:return dict(status='unknown',reason=m['why'])
    origin,axes,residual,r0=fit_rim(points(empty,center),True)
    s=(points(observed,center)-origin)@axes
    rho=np.hypot(*s[:,:2].T)
    band=(rho>24.)&(rho<31.)&(np.abs(s[:,2]-plate)<1.)
    p=s[band];spread=np.histogram(np.arctan2(p[:,1],p[:,0]),np.linspace(-np.pi,np.pi,13))[0]
    sectors=int((spread>=4).sum())
    if len(p)<80 or sectors<3:return dict(status='unknown',reason='flange coverage',support=len(p),sectors=sectors)
    offset=float(np.median(p[:,2])-plate)
    mad=float(np.median(np.abs(p[:,2]-plate-offset)))
    if mad>3*h[0]:return dict(status='unknown',reason='dispersed flange returns')
    theta=math.radians(m['tilt_deg'])
    # For the new profiles the shoulder coordinate lies on the moving
    # shell. The M2 fixed fixture uses a different axial datum and radius.
    projected=(rear-stop)*math.cos(theta)if local else rear*math.cos(theta)-stop
    middle=m['rear_center_mm']-offset-projected
    gap=middle-radius*math.sin(theta)
    # Experimental screening tolerance only; no guarantee on physical
    # tolerance or calibration. Includes the simulated 2-view depth step,
    # spatial correlation and sensor angular accuracy over the ROI span.
    margin=2.*h[1]+max(0.,30.*math.tan(math.radians(h[8]))-h[4])
    return dict(status='gap'if gap>margin else 'unconfirmed',minimum_mm=float(gap),center_mm=float(middle),
        flange_samples=len(p),flange_sectors=sectors,flange_delta_mm=offset,flange_mad_mm=mad,margin_mm=margin,
        rear_samples=m['support'],rear_sectors=m['sectors'],tilt_deg=m['tilt_deg'],rear_mad_mm=m['plane_mad_mm'])
def readimg(f):
    with np.load(f)as a:return [a[k] for k in ('depth','rays','calibration')]
def assess(empty,observed,center,fit_rim,profile,h):
    channels={k:scan(empty,o,center,fit_rim,profile,h)for k,o in observed.items()}
    usable=[a['status']for a in channels.values()if a['status']!='unknown']
    label='unknown'if not usable else 'gap'if all(v=='gap'for v in usable)else 'unconfirmed'
    return dict(status=label,eligible_for_release=False,readings=channels)
def evaluate(model,record,folder,protocol,destination,branch):
    sys.path.insert(0,str(model))
    from twin.estimate import fit_rim
    from twin.route import CENTER
    name=record.name
    p=record/'pickup/depth.npz';metadata=read(model/'model_provenance.json')
    with np.load(p)as x:empty=[x['fixture_'+a].copy()for a in ('z','rays','matrix')]
    req=read(record/'pickup/prefix.json')['request']
    h,=[s['camera']for s in read(protocol)['inputs'].values() if s['tag']==req['condition']]
    profile=(31. if name.startswith('TE')else 30.31,15.0114,19.335,(-20.07),True)
    assert sha(model/'twin/estimate.py')==read(record/'input.json')['source']['twin/estimate.py']
    for d in sorted(folder.iterdir()):
        if not d.is_dir()or branch and d.name!=branch:continue
        measurements=[]
        for f in sorted(d.glob('*_wrist.npz')):
            stage=f.stem[:-6];files={k:d/(stage+'_'+k+'.npz')for k in ('fixed','wrist')}
            if not all(u.is_file()for u in files.values()):continue
            if stage.startswith('original_')and d.name not in ('repeat','rib5'):continue
            data={k:readimg(f)for k,f in files.items()}
            outcome=assess(empty,data,CENTER,fit_rim,profile,h)
            measurements.append(dict(stage=stage,signature={k:sha(f)for k,f in files.items()},**outcome))
            print(name,d.name,stage,outcome['status'],[round(q.get('minimum_mm',-100),3)for q in outcome['readings'].values()])
        obj=dict(name=name,branch=d.name,implementation=sha(Path(__file__)),fit=sha(here.parent/'后环测高.py'),camera_mode=req['condition'],
                 profile=profile,empty=sha(p),new_observations=True,changes_motion=False,readings=measurements)
        destination.mkdir(exist_ok=True,parents=True)
        u=destination/(name+'_'+d.name+'.json');u.write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    evaluate(*[Path(k).resolve()for k in sys.argv[1:6]],sys.argv[6]if len(sys.argv)>6 else None)
