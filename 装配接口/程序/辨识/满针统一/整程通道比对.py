"""Compare independently scored deployments. No input substitution. An
optional dense geometry bound is cross-referenced only when all of the
geometric inputs are identical. Never override either native outcome."""
from 进度 import *
from 控制身份 import registered
from 压力版本 import check as solver
def inspect(v,t):
    p,g,o=paths(v,t);s=spec(v);r=read(o/'登记.json');x=read(o/'实际装载.json')
    e=read(o/'整程.json');z=read(o/'原生复核.json')
    assert r['from_tray']and x['fresh']and s['root']==r['program']==x['program']
    assert solver(s)in ('published','balance_after_limit')
    assert sha(p/'manifest.json')==x['manifest']==z['manifest']
    assert sha(p/'result.json')==x['result']==z['original_result']==e['record']
    m=read(p/'manifest.json')
    refs=['pickup/coordinates.npz','pickup/state.npz','start/poses.npy','start/carry.npz','start/packets.npz',
         'finish/m2_steps.f64','finish/trajectory.csv.poses','finish/trajectory.csv.mesh',
         'finish/trajectory.csv.guard','finish/trajectory.csv.sensing','finish/trajectory.csv.forces',
         'finish/trajectory.csv.events','finish/trajectory.csv.regrasp','harness.f64','cable_hand.f64',
         'digits.f32.hand','digits.f32','digits.f32.contact','digits.f32.split','digits.f32.fixture']
    if r['lab']=='轨道':refs.append('orbit.f64')
    codes={k:m[k]for k in refs}
    assert sha(g/'summary.json')==read(o/'指力.json')['meter']==read(o/'指力口径.json')['summary']
    phases=read(g/'summary.json')['stages']
    for name in ('transfer','entry','finish'):codes['load/'+name]=phases[name]['file_sha256']
    assert sum(row['steps']for row in phases.values())==e['steps']
    geometry={k:m[k] for k in ['pickup/parameters.json','pickup/coordinates.npz','start/poses.npy',
                                 'finish/trajectory.csv.poses']}
    if 'path.npz'in m and 'clearance.json'in m:
        geometry.update({k:m[k]for k in ['path.npz','clearance.json']})
    else:assert not e['short_verified']
    geometry.update({k:s['assembly'][k] for k in ['finish/path.py','finish/clear.py','data/grasp.xml','data/surfaces.npz']})
    entry=dict(v=v,t=t,controller=registered(v),manifest=x['manifest'],reg=sha(o/'登记.json'),
              native=e['original'],verdict=e['short_verified'],sha=sha(o/'整程.json'),program=s['root'],
              solver=solver(s),actual_steps=e['steps'],initial=canonical([r[k]for k in (
               'lab','quality','scene','case','task','harness','original','assessment','recipe','motion')]))
    return entry,codes,geometry
def compare(v,t,other):
    data,src,geo=inspect(v,t);reference,old,prior=inspect(other,t)
    assert data['initial']==reference['initial']and set(old)==set(src)and v!=other
    eq={k:src[k]==old[k]for k in src}
    matched=[k for k in geo if geo[k]==prior.get(k)]
    upper=None;recheck=paths(other,t)[2]/'微小余量复查.json'
    verified_geometry='path.npz' in geo and geo==prior
    if recheck.is_file() and verified_geometry:
        z=read(recheck);assert z['reference']==reference['sha']and z['trajectory']==geo['finish/trajectory.csv.poses']
        assert z['input']==reference['manifest'] and z['checker']==geo['finish/clear.py']
        upper=dict(separate_source=sha(recheck),original_case=other,all_poses=z['all_physics_poses'],
                   bound_mm=z['all_links_lower_mm'],direct_samples_verified=False,same_geometry_inputs=True)
    result=dict(official=False,first=reference,second=data,vectors={k:[old[k],src[k]]for k in old},equal=eq,
        complete_chosen_streams=all(eq.values()),geometry_equal=verified_geometry,geometry=geo,match_keys=matched,
        earlier_additional_check=upper,reader=sha(Path(__file__)))
    write(paths(v,t)[2]/('独立同供件-'+other+'.json'),result)
    print(t,v,other,sum(eq.values()),'of',len(eq),'geometry',verified_geometry,'unmatched', [k for k in geo if k not in matched])
if __name__=='__main__':assert __debug__;compare(*sys.argv[1:])
