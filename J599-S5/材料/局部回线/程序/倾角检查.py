"""Small-tilt sensitivity of axial projection only. No annulus, thread or housing load."""
from 生成接触 import *
def test(v):
    z=Contact.open(v)
    xy=np.loadtxt(data/'contacts.csv',delimiter=',',skiprows=1,usecols=[3,4])
    assert xy.shape==(128,2)
    rows=[]
    for m in (14.88,14.96,14.98):
        D=np.linspace(14.18,m,4101)
        for angle in (0.,.02,.05,.08):
            a=math.radians(angle)
            # Conservative check using the entire 19.84 mm shoulder radius.
            margin=z.end-m-19.84*math.sin(a)-z.end*(1-math.cos(a))
            assert margin>0.
            for az in ([0]if not angle else [0,90]):
                p=math.radians(az)
                shift=(1.-math.cos(a))*B['lip_a']+math.sin(a)*(xy@np.array([math.cos(p),math.sin(p)]))
                f=np.array([z.branch(D+h,m+h)for h in shift])
                F=f.sum(0)
                prev=np.interp(D-z.dx,D,F,left=0.)
                moment=f.T@xy
                rows.append(dict(variant='A'if v=='empty'else 'B',peak_D_mm=m,tilt_deg=angle,slope_azimuth_deg=az,
                       unloaded_shoulder_margin_mm=margin,spread_mm=np.ptp(shift),min_return_N=min(F),D_at_min_mm=D[F.argmin()],
                       max_change_in_one_table_increment_N=max(abs(F-prev)),
                       peak_axial_first_moment_Nmm=max(np.linalg.norm(moment,axis=1)),summed_cycle_Nmm=sum(z.cycle(m+h)for h in shift)))
    return rows
if __name__=='__main__':
    tags=sys.argv[1:]or ['empty','socket']
    logs=sum((test(v) for v in tags),[])
    write(result/'小倾角轴向投影.csv',logs)
