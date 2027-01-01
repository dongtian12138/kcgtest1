"""轻量交付核查。依赖 Python 3 标准库，核对确切源文件、姿态和数值证据。"""
from 通用 import *
import math,struct,zipfile
def table(f):
    with f.open('r',encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def need(condition,context):
    if not condition:raise ValueError(context)
def checkhash(name,digest):
    need(sha(components/(name+'.step'))==digest,name)
def inspect_glb(f,expected):
    with f.open('rb') as fp:
        header=fp.read(20)
        magic,version,length,count,typ=struct.unpack('<4s4I',header)
        need(magic==b'glTF'and version==2 and length==f.stat().st_size and typ==0x4E4F534A,f)
        package=json.loads(fp.read(count))
        nb,typ=struct.unpack('<II',fp.read(8))
        need(typ==0x004E4942 and nb==f.stat().st_size-fp.tell(),f)
    groups={'plug':3,'socket':1,'ring':4}
    nodes=package['nodes']
    need(nodes[0]['children']==[1,2] and nodes[2]['children']==[3,4] and nodes[2]['translation']==[0.,0.,.018],f)
    parent={k:i for i in groups.values()for k in nodes[i]['children']}
    ranks={p['name']:0 for p in expected}
    src={p['name']:p for p in expected}
    for j,p in enumerate(nodes[5:],5):
        key=p['extras']['geometry']
        d=src[key]
        need(p['extras']['material']==d['material'] and p['extras']['group']==d['group'] and parent[j]==groups[d['group']],key)
        need(max(abs(v*1000.-u)for v,u in zip(p['translation'],d['xyz'][ranks[key]]))<1.e-8,key)
        ranks[key]+=1
    need(all(ranks[k]==len(src[k]['xyz'])for k in ranks),f)
    return sum(ranks.values())
def verify(need_boolean=True):
    src=family()
    g={p['name']:p for p in src}
    need({p['name'] for p in src if p['group']=='ring'}=={'P26_mark','P26_coupling_ring','P26_rear_collar'},'旋转件')
    need(all(g[k]['material']=='copper'for k in ('P26_collet','S20_collet')),'保持夹')
    need(g['P26_rear_collar']['material']=='polymer','黑尾环材质')
    need(g['P26_rear_stop']['group']==g['P26_snap_ring']['group']=='plug','后止推环分组')
    need(S['ring_free_travel']==1.05 and L['count']==4 and L['pre']==0. and L['profile']=='paired_crowned_ramps','机理版本')
    need(abs(L['half_width_deg']-L['crest_half_deg']-L['crown_blend_deg']*.5-L['height']/L['slope_mm_per_deg'])<1.e-9,'角程')
    need(abs(((L['tight_nominal_deg']-105+L['phase_deg'])%90.)-L['half_width_deg'])<1.e-8,'入坡标定')
    for r in table(report/'独立零件回读.csv'):
        need(r['step_sha256']==sha(data/r['step_file']),r['part'])
        need(abs(float(r['relative_error']))<1.e-6,r['part'])
    overall=read(report/'总图回读.json')
    mass=read(data/'mass.json')
    cad_m=mass['cad']
    pieces=table(mechanics/'CAD质量分解.csv')
    need(len(pieces)==33,'分件数')
    for r in pieces:
        k=r['part']
        need(abs(float(r['rho_g_cm3'])-M[r['material']+'_density_g_cm3'])<1.e-9,k)
        w=float(r['rho_g_cm3'])*.001*float(r['unit_mm3'])*int(r['n_instances'])*float(r['mass_conserving_factor'])
        need(abs(w-float(r['total_g']))<1.e-9,k)
    states={}
    for code,title in labels.items():
        items=[p for p in src if code in p['mask']]
        st=root/'总装'/(title+'.step')
        gl=root/'总装'/(title+'.glb')
        row=read(report/(code+'_交付回读.json'))
        solids=sum(d['count']*len(d['xyz'])for d in items)
        need(solids=={'A':441,'B':953,'C':1081}[code]==row['solids'],title)
        need(sha(st)==row['step_sha']==overall[title]['sha256'] and sha(gl)==row['glb_sha'],title)
        need(inspect_glb(gl,items)==row['glb_instances'],title)
        need(abs(row['step_volume_rel'])<1.e-6 and abs(row['glb_mesh_relative'])<1.e-6,title)
        # The cross-format comparison is a reported measurement, not the same test.
        need(row['glb_versus_cad_within_1ppm']==(abs(row['glb_cad_relative'])<1.e-6),title)
        weights={}
        for field,prefix in (('plug','P26'),('socket','S20')):
            expected=cad_m[mass['variants'][code][field]]['mass_g']
            actual=sum(float(p['total_g'])for p in pieces if p['part'].startswith(prefix)and
                (code!='A' or p['group']!='metal_sockets_only') and
                (code=='C' or p['group']!='populated_only') and
                (code!='C' or p['part']not in ('P26_lip','P26_seal_support')))
            need(abs(expected-actual)<1.e-8,code+' '+field)
            weights[field+'_g']=actual
        states[code]=dict(solids=solids,glb_instances=row['glb_instances'],step_rel=row['step_volume_rel'],
                          glb_mesh_rel=row['glb_mesh_relative'],glb_step_rel=row['glb_cad_relative'],**weights)
    faces=read(report/'闭合表面.json')
    for k,d in faces.items():
        need(d['oriented'] and d['closed'] and d['volume_mm3']>0.,k)
    need(faces['rear_collar']['group']=='ring' and faces['rear_stop']['group']=='plug','表面归属')
    with zipfile.ZipFile(data/'表面/J599_contact.npz')as pack:
        need(pack.testzip() is None and set(pack.namelist())=={k+'_'+side+'.npy'for k in faces for side in 'vf'},'表面文件')
    fit=read(report/'装拆路径与干涉.json')
    for k,v in fit['sources'].items():checkhash(k,v)
    n_positive=sum(q['expected_interference']for q in fit['checks'])
    need(len(fit['checks'])==159 and n_positive==10,'装拆检查数')
    for q in fit['checks']:
        value=q['overlap_mm3']
        need(q['passed'] and (value>1.e-4 if q['expected_interference'] else value<1.e-6),q['feature'])
    cap=read(report/'尾环退扣.json')
    need(cap['no_deflection_gap_mm']<0.<cap['retracted_bore_clearance_mm'],'尾环退扣')
    clip=read(report/'非圆挡圈路径.json')
    need(all(v['overlap_mm3']<1.e-6 for v in clip['checks'])and clip['skipped_centering_overlap_mm3']>1.e-4,'挡圈')
    motion=read(report/'端面角程.json')
    for k,v in motion['source_step'].items():checkhash(k,v)
    need(motion['max_step_paired_limit_error_mm']<1.e-5 and motion['solid_controls']==46,'配坡')
    threads=read(report/'工作牙侧STEP间隔.json')
    for k,v in threads['source'].items():checkhash(k,v)
    need(threads['poses']==21 and threads['max_error_mm']<1.e-5,'实牙量测')
    rows=[]
    if need_boolean:
        for pose,n in [('entry',4),('middle',4),('tight',12)]:
            d=read(report/('实体接触_'+pose+'.json'))
            for k,v in d['source'].items():checkhash(k,v)
            need(len(d['checks'])==n,pose)
            for t in d['checks']:
                need(t['matched'] and t['expected_interference']==(t['overlap_mm3']>1.e-6),pose)
                rows.append(t)
    return dict(builds=states,assembly_checks=len(fit['checks']),profile_checks=motion['solid_controls'],
                noncircular_clip_checks=len(clip['checks']),thread_gap_checks=threads['poses'],
                interface_boolean_checks=len(rows),interface_boolean_status='checked'if need_boolean else 'not requested',
                caveats=['内牙越前肩余量 0.1244 mm。','GLB 对解析 STEP 的差值单列，超过 1 ppm。','装拆和弯曲为名义几何及材料假设，未完成工艺或耐久性鉴定。'])
if __name__=='__main__':
    import argparse
    c=argparse.ArgumentParser(description=__doc__)
    c.add_argument('--without-interface-booleans',action='store_true',help='明确跳过工作牙侧总布尔报告，用于局部重算')
    query=c.parse_args()
    print(json.dumps(verify(not query.without_interface_booleans),indent=2,ensure_ascii=False,allow_nan=False))
