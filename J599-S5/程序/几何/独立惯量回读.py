"""独立从完整 STEP 零件和阵列位姿复算。以原点矩累加后再回到质心。
与分件模型不同，此处直接使用熔合后的 one_piece，不读取中间零件积分表。
"""
from 实体库 import *
from collections import defaultdict
def tensor(q):
    return np.dot(q,q)*np.eye(3)-np.outer(q,q)
def check():
    parts=family()
    shapes={}
    each=[]
    for p in parts:
        f=data/p['file']
        shape=checked(loadp(f),p['count'])
        q=props(shape)
        v=q['volume_mm3']
        err=v/p['volume']-1.
        assert abs(err)<1.e-6,(p['name'],err)
        key=p['name']
        shapes[key]=q
        each.append(dict(part=key,step_file=p['file'],step_sha256=sha(f),unit_volume_mm3=v,
             manifest_volume_mm3=p['volume'],relative_error=err,n_solids=p['count'],n_instances=len(p['xyz'])))
    counts={p['name']:len(p['xyz'])for p in parts}
    volume=lambda names:sum(counts[k]*shapes[k]['volume_mm3']for k in names)
    qfree=volume(['P26_lip','P26_seal_support'])
    qfull=volume(['P26_lip_full','P26_seal_support_full'])
    factor=qfree/qfull
    savecsv(report/'独立零件回读.csv',each)
    with (mechanics/'CAD质量分解.csv').open(encoding='utf-8-sig',newline='')as fp:
        csvparts=list(csv.DictReader(fp))
    csvm={r['part']:float(r['total_g']) for r in csvparts}
    mass=read(data/'mass.json')['cad']
    rows=[]
    for code in 'ABC':
        z=defaultdict(lambda:[0.,np.zeros(3),np.zeros((3,3))])
        for p in parts:
            if code not in p['mask']:continue
            g=p['group']
            k=p['name']
            r=shapes[k]
            rho=M[p['material']+'_density_g_cm3']/1000.
            if k in ('P26_lip_full','P26_seal_support_full'):rho*=factor
            m=r['volume_mm3']*rho
            J=np.array(r['inertia_mm5'])*rho
            mc=csvm[k]+(csvm[k[:4]+'rear'] if k.endswith('_housing') else 0.)
            assert abs(m*len(p['xyz'])-mc)<1.e-6,(k,m*len(p['xyz']),mc)
            for xyz in p['xyz']:
                pos=np.array(r['com_mm'])+xyz
                for group in ([g] if g=='socket' else [g,'total']):
                    z[group][0]+=m
                    z[group][1]+=m*pos
                    z[group][2]+=J+m*tensor(pos)
        lookup=dict(socket='socket' if code=='A' else 'socket_with_optional_metal',
                    ring='ring',plug='plug_full' if code=='C' else 'plug',
                    total='plug_total_full' if code=='C' else 'plug_total')
        for g,(m,q,I) in z.items():
            com=q/m
            Ic=(I-m*tensor(com))*.001
            nominal=mass[lookup[g]]
            J0=np.asarray(nominal['I_com_kg_mm2'])
            em=abs(m/nominal['mass_g']-1.)
            ec=np.linalg.norm(com-nominal['com_mm'])
            ej=np.linalg.norm(Ic-J0)/np.linalg.norm(J0)
            print(code,g,em,ec,ej,flush=True)
            assert em<1.e-6 and ec<1.e-6 and ej<1.e-6,(code,g)
            rows.append(dict(build=code,body=g,step_mass_g=m,relative_mass_error=em,
                com_error_mm=ec,step_Izz_kg_mm2=Ic[2,2],relative_inertia_error=ej))
    savecsv(mechanics/'质量惯量直接回读.csv',rows)
    dump(mechanics/'质量独立回读.json',dict(source='直接积分各配置总成所指的 STEP 文件，按原点矩汇总。壳体以完整单件读入。',
        seal_free_volume_mm3=qfree,seal_installed_volume_mm3=qfull,seal_factor=factor,
        max_relative_mass=max(r['relative_mass_error']for r in rows),
        max_com_delta_mm=max(r['com_error_mm']for r in rows),
        max_relative_tensor=max(r['relative_inertia_error']for r in rows),assemblies=len(rows)))
if __name__=='__main__':check()
