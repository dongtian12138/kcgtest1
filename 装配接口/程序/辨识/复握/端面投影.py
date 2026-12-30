"""Axial dispersion of the visible metal annulus. The normal is measured
from a separate band of the existing depth image. Only the direction for
the existing dispersion test changes. No reference pose enters this code."""
def amend(source):
    def edit(a,b):
        nonlocal source
        if source.count(a)!=1:raise ValueError(a)
        source=source.replace(a,b)
    edit('def shell(p,fan=False,*,local_check=True):','def shell(p,fan=False,*,local_check=True,axis=None):')
    edit('band=p[(rr>15.3)&(rr<17.5)&(p[:,2]>27.)&(p[:,2]<33.),2]',
         '''metal=p[(rr>15.3)&(rr<17.5)&(p[:,2]>27.)&(p[:,2]<33.)]
        band=metal[:,2]''')
    edit('    s = dict(back=len(band), z=z, mad=width)','''    raw=width
    if fan and axis is not None:
        n=np.asarray(axis['normal'],dtype=float)
        if n.shape!=(3,) or not np.isfinite(n).all() or abs(np.linalg.norm(n)-1.)>1e-6 or n[2]<np.cos(np.radians(6.)):
            return dict(status="NO_AXIS")
        # Keep both the measured height and the original set of metal
        # returns. Remove only the common rigid slope from dispersion.
        along=metal@n
        width=np.median(abs(along-np.median(along)))
    s = dict(back=len(band), z=z, mad=width, hand_mad=raw)''')
    edit('pair=[shell(read(*x),demand is not None,local_check=False) for x in frames]',
         'pair=[shell(read(*x),demand is not None,local_check=False,axis=axis) for x,axis in zip(frames,observed)]')
    edit('proof_retention=v,proof_legacy=legacy,','proof_retention=v,proof_legacy=legacy,proof_surfaces=pair,')
    return source
