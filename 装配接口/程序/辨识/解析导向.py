"""Sufficient clearance bounds on the nominal cylindrical pilot and five
cylindrically trimmed keys. Direct geometry only. No endpoint scoring."""
import sys,csv,math,json,os,io,zipfile,hashlib,argparse
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
from 整程 import sha,base,read
sys.path.insert(0,str(base))
from 接口几何 import Model

def lower_bound(model,p,R):
    s=model.S
    # Orthogonal projection cannot enlarge a circle. The norm of its
    # translated centre is convex in the axial coordinate. Ignore the
    # extra room from the lead-in chamfer and all cut-outs in the smooth bore.
    assert R[2,2]>.99
    def upper(z0,z1):
        return max(float(np.linalg.norm(p[:2]+R[:2,2]*u))for u in [z0,z1])
    tip=7.6454 if model.te else s['band_range'][0]-.02
    pilot=s['Rsocket']-s['Rguide']-upper(0.,tip)
    side=[];inside=[]
    for j,theta in enumerate(s['N_angles_deg']):
        angle=math.radians(theta+90.)
        rad=np.array([math.cos(angle),math.sin(angle)]);tan=np.array([-rad[1],rad[0]])
        # Enlarge each chordal key to its supporting rectangle. The
        # actual cylinder trim cannot enlarge the tangential projection.
        def extremes(q):
            a=q@R[:2,:2]@rad;b=q@R[:2,:2]@tan;c=q@R[:2,2]
            branch=[q@p[:2]+a*x+c*z for x in [s['Rguide']-.12,s['Roverkey']]for z in [s['key_front'],s['key_rear']]]
            extra=abs(b)*s['key_widths'][j]*.5
            return min(branch)-extra,max(branch)+extra
        a,b=extremes(tan);side.append(s['slot_widths'][j]*.5-max(abs(a),abs(b)))
        inside.append(extremes(rad)[0]-17.)
    radial=s['Rslot']-s['Roverkey']-upper(s['key_front'],s['key_rear'])
    # Upper depth is 6 mm, the bore and slot cuts extend to at least 13.843 mm.
    axial=13.843-6.-s['Roverkey']*np.linalg.norm(R[2,:2])
    bound=min(*side,*inside,pilot,radial,axial)
    return dict(smooth_pilot_um=pilot*1000.,slot_sides_um=list(np.array(side)*1000),inner_edge_mm=min(inside),
             key_radial_um=radial*1000.,bore_end_mm=axial,bound_um=1000.*bound,positive=bool(bound>1.e-8))
def run(src,ev,trial=None):
    key=src.name+'.json';a=read(ev/'连续导向'/key);q=read(ev/'整程'/key)
    assert a['run_id']==q['receipt']['trial_manifest']
    z=Model(q['variant'],sample=q['variant']!='TE')
    if trial and (trial/'start/tap.npz').is_file():raw=(trial/'start/tap.npz').read_bytes()
    else:
        with zipfile.ZipFile(src/'短记录.zip')as file:raw=file.read(src.name+'/start/tap.npz')
    assert hashlib.sha256(raw).hexdigest()==a['sample']
    with np.load(io.BytesIO(raw),allow_pickle=False)as f:b=dict(zip(f['columns'],f['values'].T))
    t=np.column_stack([b['pose_'+v]for v in 'xyzabc'])
    points=[]
    for item in a['diagnostics']:
        step=item['step'];i=int(step//8-1);assert b['step'][i]==step
        pose=t[i];R=Rotation.from_euler('XYZ',pose[3:]).as_matrix()
        delta=lower_bound(z,pose[:3],R)
        assert abs(-pose[2]-item['before_depth_mm'])<1.e-9
        points.append(dict(step=step,depth_mm=-pose[2],lp_status=item['status'],**delta))
    out=ev/'解析导向';out.mkdir(exist_ok=True,parents=True)
    data=dict(name=src.name,spec=sha(z.model/'spec.json'),continuous=sha(ev/'连续导向'/key),script=sha(Path(__file__)),
              positive_count=sum(p['positive']for p in points),poses=points)
    (out/key).write_text(json.dumps(data,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    print(src.name,len(points),data['positive_count'],[min(t['bound_um']for t in points),max(t['bound_um']for t in points)]if points else [])
if __name__=='__main__':
    if not __debug__:raise SystemExit('checks need assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path);p.add_argument('proof',type=Path)
    p.add_argument('--trial',type=Path);a=p.parse_args();run(a.archive.resolve(),a.proof.resolve(),a.trial)
