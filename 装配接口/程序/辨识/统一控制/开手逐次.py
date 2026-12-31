"""Separate approval by the online observer, physical support at the opening,
and actual support after the whole departure. Reads compact force ledgers
only. Never infers hard contact from a rounded insertion distance."""
from pathlib import Path
from 比对实参 import read,sha,write,report
import csv,sys,math,io,json
def rows(p):
    with p.open()as stream:return list(csv.DictReader(stream))
def summarize(U,v,tag):
    x=U/v/'新策略/联试整程/整程'/tag;f=x/'finish/trajectory.csv.forces'
    out=report/v/'地面';path=out/'整程'/(tag+'.json');r=read(path);m=read(x/'manifest.json')
    assert sha(f)==m['finish/trajectory.csv.forces']==r['forces_sha']
    assert sha(x/'manifest.json')==r['receipt']['trial_manifest']
    steps={int(a['index']):a for a in rows(f)if int(a['index'])>=0}
    assert sum(int(z['steps'])for z in steps.values())==r['receipt']['late']
    hits=[j for j,stage in steps.items()if float(stage['max_stop'])>0]
    data=[]
    assert len(r['gap'])==len(r['regrasp'])==len(r['qualification'])==len(r['pair'])==len(r['preload'])
    for a,b,c,d,e in zip(r['gap'],r['regrasp'],r['qualification'],r['pair'],r['preload'],strict=True):
        i,j=int(b['turn']),int(b['open']);assert j==i+5 and j==int(a['open'])and i==int(c['turn'])==int(d['turn'])==int(e['turn'])
        t,opened=steps[i],steps[j];assert t['act']=='6'and opened['act']=='3'
        assert a['permit']==b['release']==d['permission']and a['work']==b['work']==c['above_work']
        assert a['repeated']==b['repeat']and b['original']==c['current']==e['accepted']
        alarm=bool(int(a['alarm']));free=int(opened['hand_contact_steps'])==0
        min_stop=float(opened['min_stop']);max_stop=float(opened['max_stop']);min_thread=float(opened['min_thread'])
        depth=float(opened['depth1'])
        data.append(dict(turn=i,open=j,seconds=float(opened['t1']),body_mm=depth,nominal_remaining_um=(15.0114-depth)*1000,
           actual_rotation_deg=math.degrees(float(t['spin1'])-float(t['spin0'])),advance_body_mm=depth-float(t['depth0']),
           step_load_N_min=min_stop,step_load_N_max=max_stop,step_thread_N_min=min_thread,
           first_contact_before_or_during_open=any(y<=j for y in hits),
           hand_free_all_open=free,contact_all_open=min_stop>0 and min_thread>0,
           valid=bool(int(b['valid'])),qualified=bool(int(b['original'])),work=bool(int(b['work'])),braking=bool(int(c['early'])),
           repeat=bool(int(b['repeat'])),alarm=alarm,pictures=int(b['views']),renew=bool(int(a['reacquire'])),permitted=bool(int(b['release'])),
           capacity_Nm=float(c['balanced_capacity']),lever_mm=float(e['lever_mm']),noise_mm=float(e['spread_mm'])))
    permission=[row for row in data if row['permitted']];assert len(permission)<=1
    if permission:assert permission[0]is data[-1]
    if r['mechanical_observation']:
        assert len(permission)==1 and hits and r['force_check']['stop_min_N']>0
    assert max((float(w['max_stop'])for w in steps.values()),default=0)>=0
    z=dict(version=v,name=tag,source=sha(path),code=sha(Path(__file__)),manifest=r['receipt']['trial_manifest'],
        steps_source=sha(f),first_contact=hits[0]if hits else None,first_supported_open=next((q['open']for q in data if q['contact_all_open']),None),
        depth_used_for_verdict=False,release=permission[0]['open']if permission else None,
        any_stop_before_permission=permission[0]['first_contact_before_or_during_open']if permission else None,
        mechanical=r['mechanical_observation'],approved_before_contact=bool(permission and not permission[0]['first_contact_before_or_during_open']),
        positive_before_contact=sum(q['qualified']and not q['first_contact_before_or_during_open']for q in data),
        image_compatible_precontact=sum(q['pictures']==1 and not q['first_contact_before_or_during_open']for q in data),openings=data)
    write(out/'开手逐次'/(tag+'.json'),z)
    print(v,tag,'first stop',z['first_contact'],'first loaded opening',z['first_supported_open'],'permission',z['release'],'before stop',z['approved_before_contact'],'early individual positives',z['positive_before_contact'])
if __name__=='__main__':
    assert __debug__;U=Path(sys.argv[1]).resolve()
    for v in sys.argv[2:]:
        for f in sorted((report/v/'地面/整程').glob('A_L??.json')):summarize(U,v,f.stem)
