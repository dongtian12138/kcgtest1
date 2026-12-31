"""Independent cable-view classifier. Distinguish a resolved axial patch
of the 7 mm jacket from a partial or flat one. No special radius at 55 mm.
Keep the existing tube/sector fits and background / uncertainty checks."""
from pathlib import Path
import hashlib,sys,os
from 比对实参 import report,sha,write,read,canonical
def improve(s):
    old='    if np.median(distances)>55. or np.ptp(Q[:,2])<2.*R:'
    assert s.count(old)==1
    return s.replace(old,'''    # A high radial distance alone cannot distinguish a horizontal cable.
    # Require the same central 90% used by the sector fit to cover one
    # jacket diameter along the axis, despite isolated occlusion outliers.
    z0,z1=np.percentile(Q[:,2],[5.,95.])
    if z1-z0<2.*R:''')
def check(U,v,tag):
    import numpy as np
    m=(U/v/'新策略/联试整程/A/模型').resolve();s=m/'finish/cable_view.py'
    f=U/v/'新策略/联试整程/整程'/tag;sys.path[:0]=[str(m/'finish'),str(m)]
    import cable_view as old
    local=dict(__file__=str(s),__name__='axial')
    candidate=improve(s.read_text());exec(compile(candidate,str(s),'exec'),local)
    doc=report/v/'走线观测'/(tag+'.json');ref=read(doc)
    image=f/'finish/cable_image.npz';assert sha(image)==ref['depth']
    d=dict(np.load(image));o=read(f/'pickup/prefix.json')['observations'];tilt=np.load(f/'start/packets.npz')['samples'][-1,6:8]
    matrix=np.asarray(o['observer_transform']);off=np.asarray((o.get('hover_axis')or{}).get('common_mm',[0.,0.,0.]))
    rows=[]
    for rec in ref['readings']:
        c=dict(d);delta=rec['scale_mm'];p=off.copy();key=rec['perturbation']
        if key=='depth':c['depth']=d['depth']+delta
        elif key!='original':p['xyz'.index(key[-1])]+=delta
        # Verify the exact same depth and previous estimator path, then
        # feed identical points to both fits without recalculating a shadow.
        P,W=old.cloud(c,p)
        angle=np.degrees(np.arctan2(P[:,1],P[:,0]));valid=(P[:,2]>97.)&(P[:,2]<141.)&(abs(angle-30.)<85.)
        Q=P[valid];z=angle[valid];Q=Q[abs(z-np.median(z))<20.]
        zspan=float(np.ptp(np.percentile(Q[:,2],[5.,95.])))
        assert float(np.median(np.linalg.norm(Q[:,:2],axis=1)))==rec['median_radius_mm']
        def from_cache(packet,bias,whole=False):
            if whole:return old.cloud(packet,bias,whole)
            return P,W
        local['cloud']=from_cache
        b=local['steering'](c,p,matrix,tilt);hm=b.get('measurement',{})
        if hm.get('method')==rec['method']:assert canonical(b)==rec['signal']
        rows.append(dict(change=key,level=delta,central_span_mm=zspan,path=hm.get('method'),result=canonical(b),
             observed=b['observed'],center_deg=float(np.degrees(b['parameters'][1]))if b['observed']else None,
             residual=hm.get('residual_mm'),same=canonical(b)==rec['signal']))
    angles=[x['center_deg']for x in rows if x['observed']]
    record=dict(control=False,same_frame_comparison=True,tag=tag,version=v,program=sha(Path(__file__)),old=sha(doc),
       candidate=hashlib.sha256(candidate.encode()).hexdigest(),changes=sum(x['path']!=rows[0]['path'] for x in rows),
       observed=len(angles),excursion_deg=max(angles)-min(angles)if angles else None,readings=rows)
    write(report/v/'走线候选'/(tag+'.json'),record)
    print(v,tag,rows[0]['path'],round(rows[0]['central_span_mm'],3),len(angles),'changes',record['changes'],'range',round(record['excursion_deg'],4),'unchanged',rows[0]['same'])
if __name__=='__main__':assert __debug__;check(Path(sys.argv[1]),*sys.argv[2:4])
