"""Import numeric results from the independent coaxial and free-body jigs.
The comparison never changes loads, release or pass criteria."""
from pathlib import Path
import json,hashlib,sys,csv
here=Path(__file__).resolve().parent;dest=here.parents[2]/'验证/换抓/轴向'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def dataset(src,name):
    with (src/(name+'.csv')).open(encoding='utf-8-sig') as f:items=list(csv.DictReader(f))
    def out(i):
        for k,x in i.items():
            if not x:i[k]=None
            elif k in ('build','branch','same_start_sha256','shaft_sha','source_sha256'):continue
            else:i[k]=float(x)
        return i
    return [out(r)for r in items if r['build'] in ('A','B')]
def import_jigs(src):
    names=['同起点末段三种停法','原地面台架卸力','松手后谁在转','接触起点','每段扭矩','旋紧分角度']
    a,b,c,d,e,f=[dataset(src,k)for k in names]
    record=dict(source={k:sha(src/(k+'.csv'))for k in names},code=sha(Path(__file__)),jig_only=True,
       common_state=a,drive=b,detached=c,first_contact=d,initial=[i for i in e if i['start_deg']==360 and i['end_deg']==60],
       points=[i for i in f if i['remaining_deg']in (20,10,5)])
    check(record)
    (dest/'预紧与起松.json').write_text(json.dumps(record,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
def check(r):
    assert r['jig_only']and r['code']==sha(Path(__file__))
    for build in 'AB':
        for hz in [64000,128000]:
            group={x['branch']:x for x in r['common_state']if x['hz']==hz and x['build']==build}
            assert set(group)=={'before5','first_contact','original_tight'}
            assert len({x['same_start_sha256']for x in group.values()})==1
            assert group['before5']['max_shoulder_free_N']==0
            assert all(group[k]['min_shoulder_free_N']>0 for k in ['first_contact','original_tight'])
            assert all(abs(i['free_drive_abs_Nm'])<1e-10 for i in group.values())
            assert group['first_contact']['breakaway_peak_5_Nm']<group['original_tight']['breakaway_peak_5_Nm']
        for hz in (7680,15360,30720):
            def one(name):
                s,=[i for i in r[name]if i['build']==build and i['hz']==hz];return s
            a=one('drive');b=one('detached');g=one('first_contact');v=one('initial')
            assert abs(b['ring_rot_deg']-b['body_yaw_in_tight_sign_deg']-b['relative_spin_deg'])<1e-6
            assert abs(a['hold_initial_N']-b['stop_at_start_N'])<1e-6 and abs(a['hold_last_N']-b['stop_at_end_N'])<1e-6
            assert g['first_seal_deg']>g['ring_nominal_start_deg']>5.
            assert abs(a['hold_drift_deg']+b['ring_rot_deg'])<1e-6
            print(build,hz,*[round(x,5)for x in (v['median_Nm'],b['ring_rot_deg'],a['reverse_peak_Nm'])])
if __name__=='__main__':
    assert __debug__
    if len(sys.argv)>1:import_jigs(Path(sys.argv[1]))
    else:check(read(dest/'预紧与起松.json'))
