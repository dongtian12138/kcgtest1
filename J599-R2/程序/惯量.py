"""Mass and inertia from the actual components in three configurations. Never force-fit a catalog mass."""
from pathlib import Path
import numpy as np,json,csv,math
from j599 import data,config

root=data.parent;out=root/'验证/力学'
M=config['material'];S=config['shell']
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
    for file in sorted((root/'验证/几何/零件').glob('*.json'))+sorted((root/'验证/备选').glob('*.json'))+sorted((root/'验证/备选针').glob('*.json')):
        p=json.loads(file.read_text())
        g={'零件':p['group'],'备选':'metal_sockets_only','备选针':'populated_only'}[file.parent.name];v=p['volume_mm3'];r=p['material']
        dens=M[r+'_density_g_cm3']*.001
        if p['name']in ('P26_lip_full','P26_seal_support_full'):
            # Reuse the material mass of the continuous unloaded face seal.
            # The computed shape includes a finite bulk strain and CAD refit.
            refseal=json.loads((root/'验证/几何/装针静态复核.json').read_text())
            dens*=refseal['free_seal_volume_mm3']/refseal['installed_seal_volume_mm3']
        n=len(p.get('translations_mm',[[0,0,0]]))
        rows.append(dict(part=p['name'],material=r,group=g,n_instances=n,n_solids=p['n']*n,
             unit_mm3=v,rho_g_cm3=dens*1000,total_g=n*v*dens))
        if dens==0:continue
        c=np.asarray(p['com_mm']);I=np.asarray(p['inertia_mm5'])*dens
        allp[p['name']]=[g,pack([(dens*v,c+offset,I) for offset in np.array(p.get('translations_mm',[[0,0,0]]))])]
    with (out/'CAD质量分解.csv').open('w',encoding='utf-8-sig') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)

    raw={group:pack([p for g,p in allp.values() if g==group]) for group in ['plug','ring','drive','wave','socket','metal_sockets_only']}
    raw['rotating']=pack([raw[k]for k in ('ring','drive','wave')])
    raw['plug_total']=pack([raw['plug'],raw['rotating']])
    raw['socket_with_optional_metal']=pack([raw['socket'],raw['metal_sockets_only']])
    dry=[p for k,(g,p) in allp.items() if g=='plug'and k not in ('P26_lip','P26_seal_support')]
    raw['pins']=allp['P26_pin'][1]
    raw['plug_full']=pack(dry+[p for g,p in allp.values() if g=='populated_only'])
    raw['plug_total_full']=pack([raw['plug_full'],raw['rotating']])
    assert abs(raw['plug_total_full'][0]-raw['plug_total'][0]-raw['pins'][0])<1.e-9
    res=dict(unit='g, mm, I_com in kg mm^2',basis='Geometric estimate at zero setback and zero lift. Cable and backshell excluded. No force fit to catalog.',cad={g:describe(q) for g,q in raw.items()},
        catalog_reference_g_only={'plug':ref[0],'receptacle':ref[1]},moving_components={'core':['plug'],'sleeve':['ring','drive','wave']},
        metal_contact_pairs=0,default_socket_contacts=0,alternate_socket_contacts=128,
        variants={k:dict(plug='plug_total_full'if k=='C'else 'plug_total',socket='socket'if k=='A'else 'socket_with_optional_metal',
            plug_pins=128 if k=='C'else 0,socket_contacts=0 if k=='A'else 128,engaged_pairs=128 if k=='C'else 0) for k in 'ABC'})
    (data/'mass.json').write_text(json.dumps(res,indent=2))
    for g,q in res['cad'].items():print(g,'mass_g',round(q['mass_g'],4),'Iz kg mm²',round(q['I_com_kg_mm2'][2][2],5))
if __name__=='__main__':calc()
