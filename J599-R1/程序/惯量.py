"""Mass properties about each body's true centre, with a documented catalog residual.
The ring split is derived from nickel-finished Al geometry, not refitted to a trial.
"""
from pathlib import Path
import numpy as np,json,csv,math
from j599 import data,config
from j599.lock import profile
root=data.parent;out=root/'验证/力学'
M=config['material'];S=config['shell'];G=config['detent']
ref=M['reference_plug_g'],M['reference_receptacle_g']
def parallel(r):return (r@r)*np.eye(3)-np.outer(r,r)
def pack(items):
    m=sum(p[0] for p in items)
    c=sum(w*v for w,v,J in items)/m
    I=sum(J+w*parallel(v-c) for w,v,J in items)
    return m,c,I
def describe(item):
    m,c,I=item
    assert np.allclose(I,I.T)
    assert np.linalg.eigvalsh(.5*np.trace(I)*np.eye(3)-I).min()>0
    return {'mass_g':m,'com_mm':c.tolist(),'I_com_kg_mm2':(I*.001).tolist(),'r_gyr_z_mm':float(np.sqrt(I[2,2]/m))}
def translate(q,amount):return q[0],q[1]+np.array([0,0,amount]),q[2]
def calc():
    rows=[];allp={}
    for file in sorted((root/'验证/几何/零件').glob('*.json')):
        p=json.loads(file.read_text())
        g=p['group'];v=p['volume_mm3'];r=p['material']
        dens=M[r+'_density_g_cm3']*.001
        n=len(p.get('translations_mm',[[0,0,0]]))
        rows.append(dict(part=p['name'],material=r,group=g,n_instances=n,n_solids=p['n']*n,
             unit_mm3=v,rho_g_cm3=dens*1000,total_g=n*v*dens))
        if dens==0:continue
        c=np.asarray(p['com_mm']);I=np.asarray(p['inertia_mm5'])*dens
        allp[p['name']]=[g,pack([(dens*v,c+offset,I) for offset in np.array(p.get('translations_mm',[[0,0,0]]))])]
    with (out/'CAD质量分解.csv').open('w',encoding='utf-8-sig') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    raw={group:pack([p for g,p in allp.values() if g==group]) for group in ['plug','ring','socket']}
    a,b,s=raw['plug'],raw['ring'],raw['socket']
    residual=[ref[0]-a[0]-b[0],ref[1]-s[0]]
    # Explicit unknown inertia carried separately. Central case spreads it across
    # stationary mass according to existing 3D shape. Two radial/axial alternatives
    # bracket forward versus aft concentration without asserting the cause.
    def adjust(q,dm,variant,sgn):
        m,c,I=q
        if variant=='distributed':return m+dm,c,I*((m+dm)/m)
        z,r,w={'front':(10.,14.,6.),'rear':(24.,15.,6.)}[variant]
        add=dm*np.diag([r*r/4+w*w/12]*2+[r*r/2])
        return pack([q,(dm,np.array([0.,0.,sgn*z]),add)])
    catalog={}
    for v in ['distributed','front','rear']:
        pa,pb=adjust(a,residual[0],v,1.),adjust(s,residual[1],v,-1.)
        catalog[v]={'core':describe(pa),'ring':describe(b),'plug_total':describe(pack([pa,b])),
             'socket':describe(pb),'plug_retracted':describe(pack([pa,translate(b,S['ring_free_travel'])]))}
        assert abs(catalog[v]['plug_total']['mass_g']-ref[0])<1.e-7
    legacy_m=34.91105139255524
    oldrg=math.sqrt(11.39878440881148*1000/legacy_m)
    res=dict(unit='mass g, COM and gyration mm, inertia kg mm^2 about COM. ring at forward thrust shoulder',
        note='Nominal distribution of unallocated catalog residual. Not measured inertia. No cable or backshell.',
        solved_shapes=sum(x['n_solids'] for x in rows),unique_parts=len(rows),cad={g:describe(q)for g,q in raw.items()},cad_plug=describe(pack([a,b])),
        reference_g=ref,residual_g=residual,catalog=catalog,old_ring_radius_of_gyration_mm=oldrg,
        old_ring_geom_min_radius_mm=19.0754)
    (data/'mass.json').write_text(json.dumps(res,indent=2))
    print('solids',res['solved_shapes'],'raw',res['cad_plug']['mass_g'],s[0],'delta',residual)
    print('core,ring',catalog['distributed']['core']['mass_g'],b[0], 'old and new gyration',oldrg,res['cad']['ring']['r_gyr_z_mm'])
    return res
if __name__=='__main__':calc()
