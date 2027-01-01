"""质量、质心与惯量，部件避免重复计入。支持不依赖 CadQuery 的独立回算。"""
from 通用 import *
import numpy as np
def parallel(r):
    return (r@r)*np.eye(3)-np.outer(r,r)
def pack(parts):
    parts=list(parts)
    m=sum(p[0] for p in parts)
    if not m>0:
        raise ValueError('空刚体组或零质量，请检查分组和密度')
    c=sum(w*v for w,v,J in parts)/m
    I=sum(J+w*parallel(v-c) for w,v,J in parts)
    return m,c,I
def describe(item):
    m,c,I=item
    assert np.allclose(I,I.T)
    assert np.linalg.eigvalsh(.5*np.trace(I)*np.eye(3)-I).min()>0
    return {'mass_g':m,'com_mm':c.tolist(),'I_com_kg_mm2':(I*.001).tolist(),'r_gyr_z_mm':float(np.sqrt(I[2,2]/m))}
def stations(entries):
    for p in entries:
        yield (p['name'],p['xyz'])
def compute(db,override=None):
    # Material mass of the pin seal stays fixed as its aperture expands.
    seal=read(report/'装针静态复核.json')
    correction=seal['free_seal_volume_mm3']/seal['installed_seal_volume_mm3']
    rows=[]; elements={}
    override=override or {}
    for p in db:
        k,g,r,v=p['name'],p['group'],p['material'],p['volume_mm3']
        dens=override.get(k,override.get(r,M[r+'_density_g_cm3']))
        factor=correction if k in ('P26_lip_full','P26_seal_support_full') else 1.
        rho=dens*factor*.001
        locs=p.get('translations_mm',[[0.,0.,0.]])
        n=len(locs)
        rows.append(dict(part=k,material=r,group=g,n_instances=n,n_solids=p['n']*n,unit_mm3=v,
            rho_g_cm3=dens,mass_conserving_factor=factor,total_g=n*v*rho))
        if rho==0:continue
        c=np.asarray(p['com_mm']);I=np.asarray(p['inertia_mm5'])*rho
        elements[k]=(g,pack((rho*v,c+offset,I) for offset in np.asarray(locs)))
    def group(g):
        return pack(q for role,q in elements.values() if role==g)
    raw={g:group(g) for g in ('plug','ring','socket','metal_sockets_only')}
    raw['rotating']=raw['ring']
    raw['plug_total']=pack([raw['plug'],raw['ring']])
    raw['socket_with_optional_metal']=pack([raw['socket'],raw['metal_sockets_only']])
    dry=[q for k,(g,q)in elements.items() if g=='plug' and k not in ('P26_lip','P26_seal_support')]
    raw['pins']=elements['P26_pin'][1]
    raw['plug_full']=pack(dry+[q for g,q in elements.values()if g=='populated_only'])
    raw['plug_total_full']=pack([raw['plug_full'],raw['ring']])
    assert abs(raw['plug_total_full'][0]-raw['plug_total'][0]-raw['pins'][0])<1.e-8
    groups={g:describe(q)for g,q in raw.items()}
    return groups,rows,{k:describe(q) for k,(g,q)in elements.items()}
def main():
    db=[]
    for folder,role in ((details,None),(root/'验证/备选','metal_sockets_only'),(root/'验证/备选针','populated_only')):
        for f in sorted(folder.glob('*.json')):
            p=read(f)
            if role:p['group']=role
            db.append(p)
    assert len(db)==33,len(db)
    raw,rows,items=compute(db)
    savecsv(mechanics/'CAD质量分解.csv',rows)
    variants={k:dict(plug='plug_total_full'if k=='C'else'plug_total',socket='socket'if k=='A'else'socket_with_optional_metal',
            plug_pins=128 if k=='C'else 0,socket_contacts=0 if k=='A'else 128,engaged_pairs=128 if k=='C'else 0)for k in 'ABC'}
    out=dict(unit='g, mm, I_com in kg mm^2',basis='实体积分。前肩贴合，插头原点在前缘，未计线束及附件。镀层并入基材，色带质量略去。装针时胶件按自由态体积守恒。',cad=raw,
          catalog_reference_g_only={'plug':M['reference_plug_g'],'receptacle':M['reference_receptacle_g']},
          moving_components={'core':['plug'],'sleeve':['ring']},metal_contact_pairs=0,default_socket_contacts=0,
          alternate_socket_contacts=128,variants=variants)
    dump(data/'mass.json',out)
    for k,g in raw.items():print(k,round(g['mass_g'],8),round(g['I_com_kg_mm2'][2][2],8))
    tests={
        '基准':{},'壳体铝合金2.78':{'aluminum':2.78},'壳体铝合金2.81':{'aluminum':2.81},
        '绝缘体1.50':{'insulator':1.50},'绝缘体1.65':{'insulator':1.65},'绝缘体1.80':{'insulator':1.80},
        '密封与封接1.18':{'seal':1.18},'密封与封接1.50':{'seal':1.50},
        '黑尾环1.30':{'P26_rear_collar':1.30},'黑尾环1.65':{'P26_rear_collar':1.65},
        '后止推环塑料1.35':{'P26_rear_stop':1.35},'后止推环铝2.70':{'P26_rear_stop':2.70},
        '双端保持夹树脂1.55':{'P26_collet':1.55,'S20_collet':1.55},
        '双端保持夹钢7.90':{'P26_collet':7.90,'S20_collet':7.90},
        '两种铍铜件改钢':{'P26_shield':7.90,'P26_shield_ring':7.90},
        '铝2.78绝缘1.65':{'aluminum':2.78,'insulator':1.65},
        '轻端组合':{'P26_rear_stop':1.35,'P26_rear_collar':1.30,'insulator':1.50,'seal':1.18},
        '重端组合':{'aluminum':2.81,'P26_rear_collar':1.65,'insulator':1.80,'seal':1.5}}
    sens=[]
    for case,over in tests.items():
        g,_,_=compute(db,over)
        for code,pair in variants.items():
            q=dict(case=case,build=code)
            for field,tag in (('plug',pair['plug']),('socket',pair['socket']),('ring','ring')):
                q[field+'_g']=g[tag]['mass_g']
                q[field+'_delta_g']=q[field+'_g']-raw[tag]['mass_g']
                q[field+'_com_z_mm']=g[tag]['com_mm'][2]
                q[field+'_Izz_kg_mm2']=g[tag]['I_com_kg_mm2'][2][2]
            sens.append(q)
    savecsv(mechanics/'质量敏感性.csv',sens)
    iz=lambda p:p['I_com_kg_mm2'][2][2]
    summary=dict(basis='同一几何上逐项替换密度。组合端点用于情境比较，不对应统计区间。',
       substitutions_g_cm3=tests,individual_parts=items,black_collar=dict(
         contribution_g=items['P26_rear_collar']['mass_g'],own_Izz_kg_mm2=iz(items['P26_rear_collar']),
         ring_delta_Izz_kg_mm2=iz(raw['ring'])-iz(items['P26_coupling_ring']),
         ring_gain_vs_bare_pct=100.*(iz(raw['ring'])/iz(items['P26_coupling_ring'])-1.)),
       note='静止止推环承接拉拔、斜面及键侧载荷，暂按钢的密度积分。具体材料、摩擦、磨损和牌号待样件确认。')
    dump(mechanics/'质量与惯量.json',summary)
    with (mechanics/'CAD质量分解.csv').open(encoding='utf-8-sig',newline='')as fp:
        check=list(csv.DictReader(fp))
    for k,p in variants.items():
        for name in ('plug','socket'):
            f=lambda r:r['part'].startswith('P26' if name=='plug'else'S20')
            take=lambda r:(k=='C' or r['group']!='populated_only') and (k!='A'or r['group']!='metal_sockets_only') and (k!='C' or r['part']not in('P26_lip','P26_seal_support'))
            m=sum(float(r['total_g'])for r in check if f(r)and take(r))
            assert abs(m-raw[p[name]]['mass_g'])<1.e-9
if __name__=='__main__':main()
