"""Three dual-blade U embosses on a keyed keeper. CAD neutral state, preloaded in both tracks."""
from 几何库 import *
from te38999.detent import state,blade_section,L
def keeper():
    a=L['groove_start'];b=L['groove_end']-S['ring_free_travel'];ri=L['carrier_inner_r']
    r=L['pocket_r'];top=21.2598
    shape=prof([(ri,15.115),(r,15.115),(r,top),(19.34,top),(19.34,b),(L['carrier_lip_r'],b),(L['carrier_lip_r'],a),(ri,a)])
    # Three windows and recessed end shelves. A pair of blades shares its two transverse bridges.
    half=L['halfspan'];z0=L['blade_stations'][0]-L['blade_width']/2
    z1=L['blade_stations'][1]+L['blade_width']/2;lo=L['blade_base']
    raw=[cq.Solid.makeBox(3.,2*half,z1-z0+.16,V(18.65,-half,z0-.08))]
    raw.append(cq.Solid.makeBox(L['blade_t'],2*(half+L['bridge']+.075),z1-z0+.08,V(lo,-half-L['bridge']-.075,z0-.04)))
    cutters=[rotation(x,t)for t in L['groups_deg'] for x in raw]
    groove=cq.Solid.makeBox(1.1,L['rib_width']+.13,5.94,V(20.925,-(L['rib_width']+.13)/2,15.05))
    cutters.extend(rotation(groove,t)for t in L['rib_deg'])
    # Relief slits behind the windows let the keeper pass the groove on installation.
    slit=cq.Solid.makeBox(3.05,.32,2.8,V(18.60,-.16,18.66))
    cutters.extend(rotation(slit,t)for t in L['groups_deg'])
    shape=shape.cut(*cutters).clean()
    export('P26_keeper',shape,'ring','aluminum','#877f71')
def simplify(x,eps=.00038):
    # Retain sharp features when approximating the measured mid-section.
    if len(x)<3:return x
    v=x[-1]-x[0];d=np.abs((x-x[0])@np.array([-v[1],v[0]]))/np.linalg.norm(v)
    i=d.argmax()
    if d[i]<eps:return np.vstack([x[0],x[-1]])
    return np.vstack([simplify(x[:i+1],eps)[:-1],simplify(x[i:],eps)])
def twin(theta=0.,clear=.0006):
    q=state(theta);radw=L['blade_width'];half=L['halfspan'];b=L['bridge']
    segments=[]
    for k,location in enumerate(L['blade_stations']):
        a=float(q['lift_'+str(k+1)+'_mm'])
        edges=[]
        for side in (0,1):
            pts=blade_section(a,side)
            # Neutral drawing only. Remove the small tangential end slide in the clamped bridge.
            y=pts[:,1].copy();pts[:,1]=y+(half-y[-1])*(y/y[-1])**8
            pts[:,0]+=clear*np.maximum(0.,1.-(y/4.)**2)**2
            p=simplify(pts);edge=np.vstack([p[:0:-1]*[1.,-1.],p])
            edges.append(edge)
        contour=np.vstack([edges[0],edges[1][::-1]])
        part=cq.Workplane('XY',origin=(0.,0.,location-radw/2)).polyline(list(map(tuple,contour))).close().extrude(radw).val()
        segments.append(part)
    zlo=L['blade_stations'][0]-radw/2;zhi=L['blade_stations'][1]+radw/2
    for h in [-half-b,half]:
        segments.append(cq.Solid.makeBox(L['blade_t'],b,zhi-zlo,V(L['blade_base'],h,zlo)))
    return segments[0].fuse(*segments[1:],tol=2.e-7).clean()
def leaf():
    x=twin()
    assert len(x.Solids())==1 and x.isValid()
    export('P26_blades',repeated(x,3),'ring','spring','#beae8c',3)
def check():
    housing=load('P26_housing');holder=load('P26_keeper');leaves=load('P26_blades');nut=load('P26_coupling_ring')
    rows=[]
    def clash(a,b,label,theta,play):
        u=a.intersect(b)
        v=shapeProps(u)['volume_mm3']if u.Solids()else 0.
        rows.append(dict(pair=label,degree=theta,setback=play,mm3=v))
        print(label,theta,play,v,flush=True)
        return v
    clash(nut,holder,'nut-keeper',0.,0.)
    clash(nut,leaves,'nut-blades',0.,0.)
    clash(holder,leaves,'keeper-blades',0.,0.)
    for p in [0.,.5,1.]:
        for obj,label in [(leaves,'blades-core'),(holder,'keeper-core'),(nut,'nut-core')]:
            clash(housing,obj.translate((0.,0.,p)),label,0.,p)
    for angle in [1.,2.,3.,4.,6.]:
        piece=twin(math.radians(angle))
        clash(holder,piece,'blade-keeper',angle,.0)
        clash(nut,piece,'blade-nut',angle,.0)
        clash(housing,rotation(piece,-angle).translate((0.,0.,.5)),'blade-core',angle,.5)
    # Deliberate overrun controls.
    controls=[clash(housing,holder.translate((0.,0.,p)),'forbidden',0.,p)for p in (-.025,1.025)]
    (root/'验证/几何/止退干涉.json').write_text(json.dumps(rows,indent=2))
    assert min(controls)>.1 and max(i['mm3']for i in rows if i['pair']!='forbidden')<1.e-6
if __name__=='__main__':
    if 'check'not in sys.argv:keeper();leaf()
    check()
