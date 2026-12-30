"""Re-register the fixed S3 CAD, one colour boundary/edge set held out
per fit. All inputs are extracted landmarks, never the owner's image files.
Do not substitute the sleeve's optical coordinate for the plug-body depth.
"""
from pathlib import Path
import json,csv,sys,hashlib,argparse,math
import numpy as np
from scipy.optimize import least_squares
base=Path(__file__).resolve().parents[1]
older=base.parent/'J599-R2';model=base.parent/'J599-S3/模型/spec.json'
sys.path.insert(0,str(older/'程序'))
from 侧照标定 import M,front,pts,edges,camera,names,pose0
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,lines):
    with p.open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(lines[0]),lineterminator='\n');w.writeheader();w.writerows(lines)
part=json.loads(model.read_text());s=part['shell'];u=s['grip'];r=part['ratchet']
nominal=[s['ring_out'],u['nose_radius'],u['back_radius'],r['cap_radius'],*u['blue'][::-1],
    u['ridge_end'],u['chamfer_end'],s['ring_end'],r['retainer_top'],*s['band_blue'],*s['band_red'],
    s['plug_length'],s['socket_length'],20.5994,s['flange_end']-s['flange_thickness'],s['flange_end']]
groups={'ring_blue':(0,1),'stepped_metal':(2,3,4),'socket_blue':(6,7),'flange':(9,),'socket_red':(10,11),'silhouette':(-1,-2,-3)}
# The plug rear, black collar and socket rear are not registration controls.
# Their landmarks mix the moving sleeve, fixed rear body and tip chamfers.
use={k:tag for tag,keys in groups.items()for k in keys}
def fit(n,skip=None,d=None,f=2820.):
    facts=[(i,y,a)for i,y,*a in M[n] if i in use]
    guess=np.r_[pose0[n],13.7]
    def collect(x,details=False):
        off=(x[-1]if d is None else d)
        ref=edges(n,nominal+[off,off,f,f]);C=camera(n,x[:5],f)
        values=[];out=[]
        for i,y,extra in facts:
            if not details and use[i]==skip:continue
            radius=ref[abs(i)];sigma=extra[-1]
            if i<0:
                t=pts(C,*radius,np.linspace(-np.pi,np.pi,900))[:,1]
                diff=np.array([t.min(),t.max()])-y
            else:
                p,bad=front(C,*radius,y);diff=p-np.asarray(extra[0])
                values.extend(bad/sigma)
            values.extend(diff/sigma)
            if details:
                out.extend(dict(photo=n,group=use[i],id=i,index=q,error_px=float(z),local_mm_approx=float(z/x[2]),sigma_px=sigma)for q,z in enumerate(diff))
        return out if details else np.array(values)
    # The initial guesses are the same rough values in every split. No
    # full-data camera solution, position prior, or event angle is passed.
    a=guess if d is None else guess[:5]
    lo=np.r_[guess[:2]-600.,10.,-.5,-.5];hi=np.r_[guess[:2]+600.,60.,.5,.5]
    if d is None:lo=np.r_[lo,8.];hi=np.r_[hi,18.]
    solution=least_squares(collect,a,bounds=(lo,hi),x_scale='jac',loss='soft_l1',max_nfev=160,ftol=1.e-9)
    assert solution.success and not np.any(solution.active_mask),solution
    x=solution.x
    return dict(photo=n,focal_px=f,held_group=skip if skip else 'none',fixed_sleeve=d,
        effective_sleeve_mm=float(x[5]if d is None else d),scale_px_mm=float(x[2]),
        cost=float(solution.cost),camera=x[:5].tolist()),collect(x,True)
def run(out):
    rows=[];err=[];stats={}
    for n in (2,3):
        results=[]
        for held in [None,*groups]:
            sol,lines=fit(n,held)
            rows.append(sol)
            if held:
                err.extend([x for x in lines if x['group']==held])
        for f in (2350.,2820.,3290.):
            for d in (None,s['shoulder']-s['ring_free_travel'],s['shoulder']):
                a,x=fit(n,'socket_red',d,f);rows.append(a);results.append(a)
        picked=[a['effective_sleeve_mm']for a in results if a['fixed_sleeve']is None]
        red=[x for x in err if x['photo']==n and x['group']=='socket_red']
        errors=np.abs([x['error_px']for x in err if x['photo']==n])
        assert len(errors)==sum(len(y)for i,y,*e in M[n]if i in use)
        stats[n]=dict(test_samples=len(errors),heldout_absolute_px_50_95_100=np.percentile(errors,[50,95,100]).tolist(),
            heldout_absolute_red_px_50_95_100=np.percentile(np.abs([x['error_px']for x in red]),[50,95,100]).tolist(),
            sleeve_without_red_mm=picked,visible_width_at_middle_mm=float(np.clip(s['band_red'][1]-(picked[1]-s['ring_front']),0.,np.ptp(s['band_red']))),
            sleeve_at_shoulder_reference_range_mm=[s['shoulder']-s['ring_free_travel'],s['shoulder']])
        print(n,stats[n])
    out.mkdir(exist_ok=True,parents=True);write(out/'侧照固定尺寸.csv',rows);write(out/'侧照留组.csv',err)
    (out/'侧照留组.json').write_text(json.dumps(dict(model=sha(model),landmarks=sha(older/'程序/侧照标定.py'),
     note='Camera cross-check on fitted photos. Not a new object, true depth or dimensional certification.',
     results=stats),indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=base/'验证/实物')
    run(p.parse_args().out)
