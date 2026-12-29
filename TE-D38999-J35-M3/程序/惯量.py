"""Mass and inertia from the actual components in three configurations. Never force-fit a catalog mass."""
from pathlib import Path
import numpy as np,json,csv,math
from te38999 import data,config

root=data.parent;out=root/'验证/力学'
M=config['material'];S=config['shell']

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
    for f in sorted((root/'验证/几何/零件').glob('*.json')):
        p=json.loads(f.read_text())
        g=p['group'];v=p['volume_mm3'];r=p['material'];k=p['name']
        density=M[r+'_density_g_cm3']*.001
        n=len(p.get('translations_mm',[[0,0,0]]))
        rows.append(dict(part=k,group=g,material=r,n=n,solids=n*p['n'],rho_g_cm3=density*1.e3,unit_volume_mm3=v,total_g=v*n*density))
        if density==0:continue
        c=np.asarray(p['com_mm']);I=np.asarray(p['inertia_mm5'])*density
        allp[k]=[g,pack([(density*v,c+v0,I)for v0 in np.array(p.get('translations_mm',[[0,0,0]]))])]
    raw={group:pack([p for g,p in allp.values()if g==group])for group in ('plug','ring','socket')}
    raw['plug_total']=pack([raw['plug'],raw['ring']]);raw['neutral_mid_play']=pack([raw['plug'],translate(raw['ring'],.5)])
    raw['pins']=allp['P26_pin'][1];raw['contacts']=pack([allp['S20_'+k][1]for k in ['hood','leaf','sleeve']])
    r=dict(units='g mm kg.mm^2 about local centre of mass',note='Engineering density estimates from volumes. Excludes wire harness and backshell.',contacts=128,
        cad={k:describe(v)for k,v in raw.items()})
    (data/'mass.json').write_text(json.dumps(r,indent=2))
    with (out/'CAD质量分解.csv').open('w',encoding='utf-8-sig')as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('mass g',[(k,round(v[0],4))for k,v in raw.items()],'pre-join solids',sum(q['solids']for q in rows))
if __name__=='__main__':calc()
