"""Read-only checks for incoming measurements, real-time assumptions and
the separate matched-pressure and braking experiments."""
from pathlib import Path
import json,hashlib,statistics,csv,math
here=Path(__file__).resolve().parent;v=here.parents[2]/'验证/换抓';r=v/'合力';o=v/'随环'
def read(p):return json.loads(p.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def tied(p,**expected):
    d=read(p)
    for k,f in expected.items():assert d[k]==sha(f),(p.name,k,f)
    return d
def peak(rec):return max(rec['during']['peak_finger_F123_N'])
def check():
    q=tied(r/'C_L01_project_登记.json',program=here/'合力换算.py',comparison=o/'同起点回握.json')
    a=tied(r/'C_L01_project.json',registration=r/'C_L01_project_登记.json',code=here/'合力核验.py',readback=here/'整段复核.py')
    assert q['from_grip']==133 and q['method']=='project' and not q['scored']
    assert a['common_physics']and a['same']['2.f64']['common']==12192 and a['first_response']['packet']==380
    assert min(a['first_response']['modified_columns'])>=43
    assert a['after']['retained_mm']>a['before']['retained_mm'] and peak(a['after'])>peak(a['before']) and not a['admissible']
    tied(r/'随环登记.json',program=here/'随环驱动.py',evidence=r/'C_L01_project.json')
    b=tied(r/'随环驱动.json',registered=r/'随环登记.json',script=here/'随环验收.py',compared_to=r/'C_L01_project.json',
        evaluate=here/'合力核验.py',frames=here/'回握复核.py',inspection=here/'核验估角.py')
    c=b['trial'];assert b['common']['2.f64']['common']==15455 and b['admissible']
    assert c['retained_mm']>a['before']['retained_mm'] and peak(c)<peak(a['before']) and c['gate']['valid']=='0'
    E=b['exposures'];assert E['nominal_delay_s']==.25 and not E['measured_hardware_latency']
    track=E['schedule']
    for j,y in enumerate(track):
        assert int(y['applied'])==(int(track[j-1]['pending']) if j else 0)
        if j:
            x=track[j-1];assert abs(float(y['time'])-float(x['time'])-.25)<1.e-7
            assert float(y['rotation'])<=max(float(x['rotation']),float(x['credit']))+1.e-8
    frames=[z for z in E['captures']if z['frame']>=10000]
    assert sum(t['sensor_and_fit_s']>.25 for t in frames)==E['warm_exceeding_period']
    for k,src in [('original',a['before']),('project',a['after']),('follow',c)]:
        trigger=r/('继承_'+k+'_登记.json');d=tied(trigger,program=here/'复探继承.py')
        x=tied(r/('继承_'+k+'.json'),source=trigger,observer=here/'复探继承.py',reader=here/'合力核验.py')
        assert d['prior']['qualification']['request_support']=='1' and x['prior']==d['prior']and x['before']==src
        assert x['all_shared'] and len(x['streams'])==8 and all(y['same']and y['common']==y['old_count']==y['new_count']for y in x['streams'].values())
        assert all(t['same']for t in x['images'].values()) and x['old_probe']==x['new_probe']
        assert x['new_probe']['active']==x['new_vote']['reduce_support']
        assert x['after']['gate']==x['before']['gate']
    result=tied(r/'回落对照.json',code=here/'回落验收.py',reader=here/'合力核验.py',reference=r/'回落登记.json',compared_from=r/'继承_follow.json')
    p=tied(r/'回落登记.json',source=here/'承载回落.py',previous=r/'继承_follow.json',reference=r/'法压上界.json')
    assert result['expected']==p['projected_event']and int(result['brake']['step'])==result['expected']['step']
    assert len(result['images'])>=2 and result['steps_before']<=result['shared']['2.f64']['common']
    assert math.isclose(float(result['brake']['threshold']),3*.0236*.45*30/math.hypot(1,.45)+.015)
    assert all(result['actual']['gate'][q]=='1'for q in ['valid','work','balanced'])
    assert result['new_transfer']['transfer']=='1' and result['probe']['valid']==result['probe']['active']=='1'
    assert result['meets_comparison'] and not result['release_granted'] and peak(result['actual'])<=peak(result['baseline'])
    matched=[a['before'],a['after'],c,result['actual']]
    assert len({z['before_mm']for z in matched})==1
    for t in matched:
        assert t['gate']['release']=='0' and t['during']['peak_stop_N']==0 and not t['alarm']
        assert not t['during']['flange_steps']and not t['during']['cable_contact_bytes']
        assert abs(t['retained_mm']-(t['final_mm']-t['before_mm']))<1.e-9
        for x in t['moments']:assert abs(x['max_moment_Nm']-sum(x['normal_Nm'])-sum(x['shear_Nm']))<1.e-6
    f=tied(r/'法压上界.json',program=here/'法压上界.py',table=r/'法压上界.csv')
    assert f['fixed_load']and not f['controller_input'] and not f['scored']and len(f['cases'])==8
    for t in f['cases']:
        assert t['overrun_Nm']<2.e-6
        for entry in [t['actual_max100'],t['end100'],t['bound_max100'],*t['frames']]:
            assert entry['steps']==768 and entry['relaxed_Nm']+2.e-6>=entry['measured_Nm']
            assert abs(entry['measured_Nm']-entry['normal_Nm']-entry['shear_Nm'])<1.e-6
    z=[]
    for p in sorted((o/'时延').glob('*.json')):
        ref=r/'随环驱动.json'if p.name=='回握图码.json'else o/'同图'/p.name
        y=tied(p,full=here/'外环配准.py',source=here/'角度时延.py',previous=ref)
        assert not y['scored']and not y['latency_of_hardware']and not y['physically_replayed']
        assert y['changed']==0 and y['same']==len(y['observations'])
        assert all(x['same']and x['reference']==x['candidate']for x in y['observations'])
        z.extend(y['observations'])
    assert len(z)==144
    print('C01 同起点四次，原始止口均未承力。角度码一致',len(z),'读数冷热分列')

def adjacent():
    x=tied(r/'相邻回握.json',code=here/'相邻核查.py',record=r/'相邻登记.json',previous=r/'回落对照.json')
    y=tied(r/'相邻登记.json',prefix=r/'回落对照.json',version=here/'相邻再握.py')
    assert not y['scored']and not x['scored'] and x['registered'] and x['full_additional_window']
    assert len(x['shared'])==8 and x['shared']['2.f64']['common']==83611
    h=read(r/'回落对照.json')['actual'];a=x['second'];c=x['all_following']
    assert x['turns'][0]==h['gate']and x['turns'][1]==a['gate']
    assert x['turns'][0]['views']=='0'and x['turns'][1]['views']=='-2'and not any(int(q['release'])for q in x['turns'])
    assert math.isclose(a['final_mm']-h['final_mm'],x['retained_including_opening_mm'])
    assert not x['met_position_comparison'] and max(c['peak_finger_F123_N'])>peak(h)
    assert c['peak_stop_N']==0 and not c['flange_steps']and not x['alarms']
    assert math.isclose(float(x['alignment'][0]['shift_deg'])+float(x['alignment'][0]['available']),56.)
if __name__=='__main__':
    assert __debug__
    check()
    adjacent()
