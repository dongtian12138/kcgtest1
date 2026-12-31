"""Check the independent reversal jig against the exact robot thread mesh.
No control signal or parameter is changed. Distinguish spring setpoint,
ring travel, slide of the shell, and user-reported unloaded motion.
"""
from pathlib import Path
import csv,hashlib,json,sys,math,itertools
here=Path(__file__).resolve().parent;folder=here.parents[2]/'验证/换抓/轴向'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
def records(f):
    with f.open(encoding='utf-8-sig')as h:return list(csv.DictReader(h))
def save(src,z):
    src=Path(src);z=Path(z)
    geo=read(src/'牙侧几何.json')
    shared={kind:sha(z/'构建'/kind/'模型/finish/socket.bin')for kind in ['A','B','C','TE']}
    results=[]
    for i in records(src/'同角度双向结果.csv'):
        k={a:i[a]for a in ('build','start')}
        k.update({a:int(i[a])for a in ('return_sign','hz','actual_reached_60')})
        k.update({a:float(i[a])for a in ('initial_loose_deg','requested_endpoint_deg','turn_actual_deg',
                            'actual_at_rest_deg','nut_delta_mm','core_delta_mm','relative_delta_mm')})
        results.append(k)
    d=dict(model='J599-S3',unpinned_only=True,reported_reversal_deg_approx=60,reported_axial_movement='not perceived',
        installed_sockets='unresolved',physical_acceptance=False,retrospective=True,analysis=sha(Path(__file__)),
        provenance={f:sha(src/f)for f in ('同角度双向结果.csv','机器人三维牙面.csv','牙侧几何.json','双向试验.py','牙侧复核.py')},
        mesh=shared,geometry=geo,mesh_tests=[{k:float(v)for k,v in i.items()}for i in records(src/'机器人三维牙面.csv')],samples=results)
    check(d)
    (folder/'双向边界.json').write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
def check(d):
    assert d['analysis']==sha(Path(__file__))
    assert d['unpinned_only'] and d['retrospective'] and not d['physical_acceptance']
    g=d['geometry'];lead=g['lead_mm_rev']
    assert all(d['mesh'][k]==g['mesh_sha256']for k in ['A','B','C','TE'])
    assert math.isclose(g['nominal_deg'],360*g['nominal_mm']/lead)
    assert len(d['mesh_tests'])==4
    for q in d['mesh_tests']:
        assert abs(q['final_angle_deg']-q['initial_angle_deg']-60*q['return_sign'])<1e-8
        delta=max(0.,q['end_lo_mesh_mm']-q['start_hi_mesh_mm'],q['start_lo_mesh_mm']-q['end_hi_mesh_mm'])
        assert abs(delta-q['mesh_min_movement_mm'])<1e-8 and delta>1.
        assert abs(lead/6-g['nominal_mm']-q['ideal_min_movement_mm'])<1e-8
    pairs={}
    for q in d['samples']:
        code=q['build'],q['start'],q['return_sign'],q['hz']
        assert code not in pairs
        assert abs(q['nut_delta_mm']-q['core_delta_mm']-q['relative_delta_mm'])<1e-8
        assert bool(q['actual_reached_60'])==(q['turn_actual_deg']>=60.)
        assert q['nut_delta_mm']*q['return_sign']>0.
        if code[1:3]==('catch_plus_10',1):
            assert q['requested_endpoint_deg']==60. and not q['actual_reached_60']
        else:assert q['actual_reached_60'] and q['turn_actual_deg']<60.1
        pairs[code]=q
    keys=list(itertools.product('AB',('mid_100','catch_plus_10'),(1,-1)))
    assert len(pairs)==2*len(keys)
    for k in keys:
        a,b=(pairs[k+(h,)]for h in [64000,128000])
        assert abs(a['turn_actual_deg']-b['turn_actual_deg'])<.15
        assert abs(a['nut_delta_mm']-b['nut_delta_mm'])<.001
    print('S3 nominal unengaged angle %.5f deg, 60 deg minimum translation %.6f mm'%(g['nominal_deg'],min(q['mesh_min_movement_mm']for q in d['mesh_tests'])))
def motion():
    r=read(folder/'实转与回腕.json')
    assert r['retrospective'] and r['code']==sha(here/'反向动作.py')
    variants={'基准复握':'','提前承载':'提前验证','静置复核':'静置验证','定心投影':'定心验证','余隙复证':'联试验证'}
    for x in r['motion']:
        if x['label']in variants:
            b=read(folder.parent/variants[x['label']]/'地面/整程'/(x['trial']+'.json'))
            assert b['receipt']['trial_result']==x['result']
        assert x['commanded_negative']==[k for k in x['turns'] if k['commanded_turn_deg']<0.]
        for i in x['turns']+list(x['largest_backward'].values())+[x['ends'],x['largest_open_reset'],x['largest_loaded_reversal']]:
            if not i:continue
            assert abs(i['ring_socket_mm']-i['body_socket_mm']-i['ring_body_axial_mm'])<1e-7
            assert abs(i['ring_seat_deg']-i['body_seat_deg']-i['ring_body_deg'])<1e-6
        o=x['largest_open_reset'];u=x['largest_loaded_reversal']
        if o:assert o['positive_ring_frames']==0 and o['hand_seat_deg']<0.
        if u:assert u['positive_ring_frames']==u['samples'] and u['ring_body_deg']<0.
if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    if len(sys.argv)==3:save(*sys.argv[1:])
    else:check(read(folder/'双向边界.json'))
    motion()
