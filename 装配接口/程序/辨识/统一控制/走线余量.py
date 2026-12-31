"""Re-read the original exposure. One-at-a-time camera translation and
one depth code changes. An optical output check, not an assembly rerun.
No access to gear, solver contacts, initial key or assembly labels."""
from pathlib import Path
import sys,numpy as np,os
from 比对实参 import read,write,report,sha,canonical
def check(U,v,tag):
    root=U/v/'新策略/联试整程';m=(root/'A/模型').resolve();t=root/'整程'/tag;f=t/'finish'
    sys.path[:0]=[str(m/'finish'),str(m)]
    from cable_view import cloud,steering,steering_for
    from twin import sensor
    view=f/'cable_image.npz';record=f/'request.json';r=read(record)['corridor']
    x=dict(np.load(view));b=read(t/'pickup/prefix.json')['observations']
    tilt=np.load(t/'start/packets.npz')['samples'][-1,6:8]
    bias=np.asarray((b.get('hover_axis')or{}).get('common_mm',[0.,0.,0.]))
    pose=np.asarray(b['observer_transform']);a=steering_for(x,t/'start')
    assert a==r,(a,r)
    spec=read(m/'finish/protocol.json')['inputs']
    configs={v['tag']:v['camera']for v in spec.values()}
    cfg=configs['standard'];pitch=cfg[1];sigma=cfg[7]
    def one(row,idx,sign):
        d=dict(x);q=bias.copy()
        if idx<3:q[idx]+=sigma*sign
        else:d['depth']=x['depth']+sign*pitch
        obs=steering(d,q,pose,tilt);measure=obs.get('measurement',{})
        P,_=cloud(d,q);angle=np.degrees(np.arctan2(P[:,1],P[:,0]))
        valid=(P[:,2]>97.)&(P[:,2]<141.)&(abs(angle-30.)<85.)
        Q=P[valid];z=angle[valid]
        if len(Q):Q=Q[abs(z-np.median(z))<20.]
        h=float(np.ptp(Q[:,2])) if len(Q)>0 else None
        rad=float(np.median(np.linalg.norm(Q[:,:2],axis=1))) if len(Q)>0 else None
        return dict(perturbation=row,scale_mm=float((sigma if idx<3 else pitch)*sign),method=measure.get('method'),observed=obs['observed'],
           height_range_mm=h,median_radius_mm=rad,center_deg=float(np.degrees(obs['parameters'][1]))if obs['observed']else None,
           radius_trigger=None if rad is None else rad>55.,height_trigger=None if h is None else h<7.,
           signal=canonical(obs))
    items=[one('original',0,0.)]+[one(k,i,s)for i,k in enumerate(['camera_x','camera_y','camera_z','depth'])for s in (-1.,1.)]
    assert items[0]['signal']==canonical(a)
    known=[w for w in items if w['observed']]
    angles=[z['center_deg']for z in known]
    summary=dict(case=tag,version=v,assembly=False,nominal_request=sha(record),depth=sha(view),packets=sha(t/'start/packets.npz'),
        camera=sha(m/'finish/cable_view.py'),physical_configuration=sha(m/'finish/protocol.json'),code=sha(Path(__file__)),
        observed=len(known),branch_changes=sum(x['method']!=items[0]['method'] for x in items),
        excursion_deg=(max(angles)-min(angles))if angles else None,baseline_method=a['measurement']['method'],readings=items)
    write(report/v/'走线观测'/(tag+'.json'),summary)
    print(v,tag,items[0]['method'],round(items[0]['median_radius_mm'],5),round(items[0]['height_range_mm'],3),
          summary['branch_changes'],round(summary['excursion_deg'],4))
if __name__=='__main__':assert __debug__;check(Path(sys.argv[1]).resolve(),*sys.argv[2:])
