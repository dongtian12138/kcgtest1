"""Independent triangle collision checks on a tilted, eccentric unloaded pair."""
from 牙面检具 import *
from j599.grip import read_surface
from scipy.spatial.transform import Rotation
def first(shape,psi,xy,tilt,exact):
    # Discover initial tooth collision by advancing from outside, then bisect.
    def test(z):return shape.collide(z,psi,tilt,xy)
    lo=6.9
    if test(lo):raise RuntimeError('initial clash')
    for x in np.arange(6.92,9.401,.02):
        if test(x):break
        lo=x
    else:raise RuntimeError('no tooth found')
    hi=x
    for j in range(13):
        mid=(lo+hi)/2.
        if test(mid):hi=mid
        else:lo=mid
    return (lo+hi)/2.
def main():
    a=Pair(list(read_pair(data/'表面/threads_0.50.bin')))
    b=Pair(list(read_pair(data/'表面/threads_0.25.bin')))
    shell=Pair([read_surface('socket'),read_surface('core')])
    g=Clearance();rows=[]
    for i in range(26):
        e=2*math.pi*i/26.
        phi=(i+.385)*2*math.pi/(26*3)
        tilt=np.deg2rad([.22*math.cos(e*3.),.28*math.sin(e*2.)])
        xy=[.084*math.sin(e*4.),.067*math.cos(e)]
        ref=g.first(phi)
        x,y=[first(sh,phi,xy,tilt,ref)for sh in (a,b)]
        # Only the metal housing is included in this gate. The selected tilt
        # does not encode knowledge of which pose will be geometrically admissible.
        clash=[D for D in (.9,2.,4.,6.,y)if shell.collide(D,0.,tilt,xy)]
        rows.append(dict(case=i,ring_deg=math.degrees(phi),tilt_x_deg=math.degrees(tilt[0]),tilt_y_deg=math.degrees(tilt[1]),
            dx_mm=xy[0],dy_mm=xy[1],aligned_mm=ref,coarse_mm=x,fine_mm=y,resolution_diff_um=(x-y)*1.e3,
            change_um=(y-ref)*1.e3,metal_clash_at_test_stations=bool(clash)))
        print(i,round(y,5),round((x-y)*1.e3,3),clash,flush=True)
    writecsv(out/'偏姿初触.csv',rows)
    angles=np.arange(0.,120.,.125)
    depths=np.array([g.first(np.deg2rad(p))for p in angles])
    val=dict(aligned_first_mm_min_max=[depths.min(),depths.max()],n=len(angles),at_or_before_785=int((depths<=7.85).sum()),
             tilted_points=len(rows),clashes=sum(int(v['metal_clash_at_test_stations'])for v in rows),
             max_refinement_change_um=max(abs(r['resolution_diff_um'])for r in rows),
             note='Axial setback zero. Excludes flexible fingers, seals and gravity. Static samples, not a trajectory or probability.')
    (out/'初触相位.json').write_text(json.dumps(val,indent=2))
if __name__=='__main__':main()
