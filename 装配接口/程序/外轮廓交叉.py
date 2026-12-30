"""Read-only metrology of the photos by column scans.
Fix the CAD and the camera before extracting any silhouette samples.
Only numbers are stored. Image sources stay with their owner.
"""
from 照片交叉 import base,s,u,fit,camera,write,model,sha,pts,M
from 槽距定标 import angle,views
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from pathlib import Path
from PIL import Image
import numpy as np,sys,json,argparse
cad=model.parent/'表面/J599_contact.npz'
def envelope(cam,roll,cols):
    with np.load(cad,allow_pickle=False)as raw:
        v=raw['nut_v'].astype(float);f=raw['nut_f']
    r=np.hypot(v[:,0],v[:,1])
    assert abs(r.max()-s['ring_out'])<1.e-4
    phi=np.arctan2(v[:,1],v[:,0])+roll
    q=pts(cam,15.-v[:,2],r,phi)
    # Vertical scan-line intersections with projected triangle edges; pinhole
    # projection preserves straight segments, including silhouette creases.
    low=[];high=[]
    for z in range(3):
        a=q[f[:,z]];b=q[f[:,(z+1)%3]]
        c=a[:,0]<b[:,0];low.append(a[c]);high.append(b[c])
    a=np.vstack(low);b=np.vstack(high);bound=[]
    for x in cols:
        ids=(a[:,0]<=x)&(b[:,0]>x)
        assert ids.any()
        v=a[ids,1]+(x-a[ids,0])/(b[ids,0]-a[ids,0])*(b[ids,1]-a[ids,1])
        bound.append([v.min(),v.max()])
    return np.array(bound)
def project(cam,phi,r,x):
    off,f,o,A,B,C=cam
    k=(x-off[0])/f;p=o+r*(B*np.sin(phi)+C*np.cos(phi));a=(k*p[2]-p[0])/(A[0]-k*A[2])
    t=p+A*a
    return off[1]+f*t[1]/t[2],15.-a
def scan(n,path,adj):
    with Image.open(path)as img:
        assert img.size==(4080,2296)
        raw=np.asarray(img)
        assert raw.ndim==3 and raw.shape[-1]==3
    # Register the camera on the axial features only. Exclude the min/max y
    # observations used to select two broad search bands. No radial rescaling.
    sol,lines=fit(n,'silhouette');cam=camera(n,sol['camera'],sol['focal_px'])
    x,y=next((x,y)for k,x,y,z in views if k==n)
    radius=s['ring_out'];phase=np.mean(angle(cam,radius,x,np.array(y[1])))
    shift=phase-np.deg2rad(u['slot_phase_deg'])
    slots=[];collected=[]
    for slot,measured in enumerate(y):
        for j,yy in enumerate(measured):
            phi=phase+(slot-1)*np.pi/4+(2*j-1)*np.arcsin(u['flat_width']/(2.*radius))
            est,depth=project(cam,phi,radius,x)
            slots.append(dict(image=n,x_px=x,slot=slot,edge=j,orientation_source=slot==1,measured_y_px=yy,
                estimated_y_px=float(est),error_px=float(est-yy),nominal_station_mm=float(depth),
                in_grip=bool(u['chamfer_end']<depth<u['ridge_end'])))
    # A 121 px-wide common band in each view is in the centre of the grip.
    # The CAD predictions never determine which measured edge to use.
    cols=np.arange(x-60,x+61,4)
    bound=envelope(cam,shift,cols)
    for j,center in enumerate(next(y0 for k0,y0,*a in M[n] if k0==-2)):
        for i,xx in enumerate(cols):
            a=raw[center-65:center+66,xx-3:xx+4,:].astype(float)
            intensity=np.median(a.mean(axis=2),axis=1)
            width=adj
            grad=gaussian_filter1d(intensity,width,order=1)*(-1 if j else 1)
            strongest=np.argmax(grad[10:-10])+10
            # The strongest gradient may be the groove immediately inside
            # the silhouette. Enter from background, retaining the original
            # strongest-contrast result and alternate thresholds for audit.
            def outermost(fraction):
                res=find_peaks(grad[8:-8],height=fraction*grad[strongest])[0]+8
                return int(res[-1]if j else res[0])if len(res)else int(strongest)
            at=outermost(1./3)
            g=grad[at-1:at+2]
            pos=at+(.5*(g[0]-g[2])/(g[0]+g[2]-2*g[1])if g[1]>min(g[0],g[2])else 0.)
            yy=center-65+pos
            collected.append(dict(image=n,x_px=int(xx),side=j,smoothing_px=adj,contrast_per_px=float(g[1]),
                measured_px=float(yy),CAD_px=float(bound[i,j]),error_px=float(bound[i,j]-yy),
                strongest_px=int(center-65+strongest),outer_fifth_px=int(center-65+outermost(.2)),
                outer_half_px=int(center-65+outermost(.50))))
    return collected,slots,sol,phase
def main(files,dest):
    lines=[];laps=[];details={}
    for n,path in zip((2,3),files):
        for f in [1.,2.,4.]:
            a,b,sol,phase=scan(n,path,f)
            lines+=a
            if f==2.:laps+=b
        per=[x for x in lines if x['image']==n]
        results={}
        for j,name in enumerate(['upper','lower']):
            y=[x for x in per if x['side']==j]
            diff=np.array([x['error_px']for x in y if x['smoothing_px']==2.])
            assert len(diff)==31
            spread=np.ptp(np.array([x['measured_px']for x in y]).reshape(3,31),axis=0)
            limits=[abs(x['outer_half_px']-x['outer_fifth_px'])for x in y if x['smoothing_px']==2.]
            original=[abs(x['CAD_px']-x['strongest_px'])for x in y if x['smoothing_px']==2.]
            results[name]=dict(strongest_abs_50_95_100=np.percentile(original,[50,95,100]).tolist(),
                threshold_spread_px_50_95_100=np.percentile(limits,[50,95,100]).tolist(),median_signed_px=float(np.median(diff)),abs_error_50_95_100=np.percentile(abs(diff),[50,95,100]).tolist(),
                rough_mm_at_object_axis_50_95_100=(np.percentile(abs(diff),[50,95,100])/sol['scale_px_mm']).tolist(),
                edge_spread_50_95_100=np.percentile(spread,[50,95,100]).tolist())
        mids=[x for x in per if x['smoothing_px']==2.]
        def widths(key):
            p=np.array([x[key]for x in mids]).reshape(2,31)
            assert np.array_equal([x['x_px']for x in mids[:31]],[x['x_px']for x in mids[31:]])
            return p[1]-p[0]
        predicted=widths('CAD_px')
        width={k:dict(observed_median_px=float(np.median(widths(k))),
                   median_ratio_error_pct=float(100*np.median(predicted/widths(k)-1)),
                   abs_pct_95=float(np.quantile(abs(100*predicted/widths(k)-100),.95)))
               for k in ('measured_px','strongest_px','outer_fifth_px','outer_half_px')}
        details[n]=dict(CAD_width_px_median=float(np.median(predicted)),width_test=width,scale_at_axis=sol['scale_px_mm'],slot_phase_deg=float(np.degrees(phase)),boundaries=results)
        print(n,details[n]);print([(a['slot'],a['edge'],round(a['error_px'],2),a['in_grip'])for a in b])
    dest.mkdir(exist_ok=True,parents=True)
    write(dest/'投影直径.csv',lines);write(dest/'槽位复核.csv',laps)
    data=dict(transfer='fixed mesh and optics, orientation from one central flat per photo',surface_sha=sha(cad),model_sha=sha(model),records=details)
    (dest/'外轮廓.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('side_images',type=Path,nargs=2)
    p.add_argument('--out',type=Path,default=base/'验证/实物');z=p.parse_args()
    main(z.side_images,z.out)
