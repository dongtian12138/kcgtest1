"""One global depth frame, no phase, identity, dynamics or masks."""
import numpy as np
def cap(z, r, c, quantum=.5, *, blocks=True, omit=-1):
    good=np.isfinite(z)&(z>20.)&(z<10000.)
    x=(r[good]@c[:3,:3].T)*z[good,None]+c[:3,3]
    rho=np.linalg.norm(x[:,:2],axis=1)
    def band(a,b,l,h):
        use=(rho>a)&(rho<b)&(x[:,2]>l)&(x[:,2]<h)
        if omit>=0:
            use &= ((x[:,0]>0).astype(int)+2*(x[:,1]>0))!=omit
        xy=x[use,:2]
        height=x[use,2]
        if blocks:
            # Equal weight for spatial blocks, not a pixelwise confidence interval.
            block=np.floor(xy/4).astype(int)
            keys=block[:,1]*100+block[:,0]
            k,n=np.unique(keys,return_counts=True)
            height=np.array([np.median(height[keys==j]) for j in k[n>=8]])
        if len(height)<(4 if blocks else 32):return np.nan,len(height),np.nan
        # Unknown tilt and lens error: use the median and report dispersion.
        mid=np.median(height);mad=np.median(abs(height-mid))
        return mid,len(height),float(mad)
    base,n0,s0=band(23,29,-23,-17)
    lid,n1,s1=band(6,14.5,13,26)
    # Nominal body cap to mating face and socket face to flange.
    stack=31.0134+19.685
    depth=stack-(lid-base)
    classes=int(s0<=quantum and s1<=quantum)
    return dict(ref=n0,lid=n1,base_mad=s0,top_mad=s1,valid=classes,estimate=depth,
                reading=quantum*np.rint(depth/quantum) if classes else np.nan)
