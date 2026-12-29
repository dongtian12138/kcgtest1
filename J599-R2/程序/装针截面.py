"""Revolve the pin-expanded *free* seal from the same unit-cell solve as the working curve."""
from 轴对称 import *
from shapely.geometry import LineString
def installed(m):
    tag=root/'构建/FEM'/f'lip_populated{m}_n{40*m}'
    a=Solid('lip',m,kp=12000.,beta=.25,vol_log=True,socket_metal=True)
    x=a.x.copy()
    p=tag/'field.npz'
    if p.exists():
        f=np.load(p,allow_pickle=False);assert np.array_equal(f['initial'],x)
        return a,f['preloaded']
    for r in np.linspace(B['lip_hole_unloaded']/2,B['pin_d']/2,11):
        a.pin_radius=r;x,d=a.solve(x,a.begin-.21,maxiter=180)
        assert abs(d['force_N'])<1e-7
    return a,x
def section(m=10):
    a,x=installed(m)
    q=dict(a.boundary);order=[0]
    while q[order[-1]]!=0:order.append(q[order[-1]])
    raw,u=a.x[order],x[order].copy()
    def idx(r,z):return int(np.linalg.norm(raw-[r,z],axis=1).argmin())
    c=B['lip_c'];h=B['pin_support'];R=B['lip_base_d']/2
    peak=idx(R,c);foot=idx(B['lip_funnel_end_radius'],h)
    inner=idx(B['lip_hole_unloaded']/2,B['lip_funnel_start'])
    # Project the penalty penetration back to the pin skin before CAD.
    r=B['pin_d']/2
    pen=max(0.,r-u[:,0].min());assert pen<.0004
    u[:,0]=np.maximum(u[:,0],r)
    uncut=u.copy()
    # The support is a continuous plate. Split it on the same plane as the empty plug.
    u[peak,1]=c
    def simplify(arr):
        s=LineString(arr);points=s.simplify(.00065,preserve_topology=False)
        assert s.hausdorff_distance(points)<.0007
        return np.asarray(points.coords)
    outer=simplify(u[:peak+1])
    wall=u[foot:inner+1].copy()
    assert (np.diff(wall[:,1])<0).all()
    mid=np.interp(c,wall[::-1,1],wall[::-1,0])
    top=np.vstack([wall[wall[:,1]>c],[mid,c]])
    low=np.vstack([[mid,c],wall[wall[:,1]<c]])
    back=simplify(top);free=simplify(low)
    poly=np.vstack([outer,free])
    d=dict(source='lip_populated press-fit before mating',mesh=m,penalty_projection_mm=pen,
         support_plane_shift_mm=float(c-uncut[peak,1]),simplification_tolerance_mm=.00065,
         pin_radius_mm=r, lip_rz=poly.tolist(), support_wall_rz=back[::-1].tolist(),installed_nose_mm=float(uncut[:,1].min()),
         installed_outer_land_radius_mm=float(uncut[:peak+1][raw[:peak+1,1]<=B['lip_b'],0].max()))
    print({k:v for k,v in d.items()if not isinstance(v,list)},len(poly),len(back))
    (data/'备选/装针胶件截面.json').write_text(json.dumps(d,indent=2))
if __name__=='__main__':section()
