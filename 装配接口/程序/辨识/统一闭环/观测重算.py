"""Recompute the view-selection geometry and actuator aperture from
command-time encoder packets. Only robot joint samples may enter the mask.
The holding loads are audited elsewhere."""
from 支点 import *
import numpy as np,math
from 视野 import planner
from 指令与驱动 import raw

def inspect(U,t,model,folder,cam,base,source):
    sys.path[:0]=[str(model/'finish'),str(model)]
    from twin import proof
    f=folder/base
    def data(key):return table(f.with_name(f.name+'.'+key))
    decisions=data('regrasp')
    quals={int(r['turn']):r for r in data('qualification')}
    schedule=read(t/'finish/request.json');strokes=schedule['actions'];central=schedule['corridor']['parameters'][1]
    poses=raw(f.with_name(f.name+'.poses'),31);sensor=raw(f.with_name(f.name+'.sensing'),14)
    with np.load(t/'pickup/depth.npz')as z:
        empty=[z['fixture_'+k] for k in ('z','rays','matrix')]
    cover=planner(empty,(30.31,15.0114))
    forces={int(a['index']):a for a in data('forces')}
    turns={int(a['index']):a for a in data('policy')if a['record']=='turn'}
    reserves=data('reserve')
    camera=cam/'optics.jsonl';plans=cam/'view_plan.jsonl'
    before=[json.loads(a)for a in plans.read_text().splitlines()] if plans.is_file()else []
    during=[json.loads(a)for a in camera.read_text().splitlines()] if camera.is_file()else []
    assert [r['read'] for r in during]==[int(v['open'])for v in decisions if v['views']!='-2']
    results=[]
    for r,e in zip(before,during,strict=True):
        j=int(e['read']);b=forces[j];tv=float(b['t0']);time0=float(r['clock'])
        assert j==r['action'] and abs(time0-tv-strokes[j][1]+.25)<1.e-6
        idx=np.searchsorted(poses[:,0],time0-1.e-7)
        assert idx<len(poses)and abs(poses[idx,0]-time0)<1.e-7
        x=proof.encode(poses[idx,1:22])
        assert np.array_equal(x,np.array(r['encoded']))
        packets=sensor[sensor[:,1]==j];delta=math.radians(float(packets[0,10]))-central
        assert abs(delta-r['change_rad'])<1.e-8
        selected,a,c=cover(x,delta)
        assert list(a)==r['stay'] and list(c)==r['mid'] and selected==r['selection']
        roll=math.radians(float(packets[-1,10]-packets[0,10]))
        assert abs(roll+delta*selected)<1.e-8
        assert abs(float(b['t1'])-e['clock']-.5)<1.e-7
        results.append(dict(open=j,plan_s=time0,frame_s=e['clock'],clock_index=int(idx),encoded=x.tolist(),
            current=list(a),mid=list(c),center=bool(selected),command_deg=math.degrees(roll),plan_cost_s=r['cost_s'],
            nominal_planning_s=.25,exposure_room_s=.5,available=e['compatible'],margin=e['depth_step'],
            hand_load_steps=int(b['hand_contact_steps']),pulse_material=sha(cam/f'exposure_{j}.npz')))
    room=[]
    for r in reserves:
        j=int(r['turn']);vote=quals[j];requested=float(turns[j]['command_deg']);limit=float(vote['extent_deg'])
        if r['active']=='1':
            test=float(r['total_deg']);budget=float(r['room_deg'])
            assert test<=budget+1e-6 and budget<=5.5+1.e-6 and requested+test<=limit+1.e-6,(j,requested,test,budget,limit)
        else:test=None;budget=None
        assert abs(requested)<=abs(limit)+1.e-6
        assert abs(limit)<=strokes[j][2]+1e-6
        room.append(dict(turn=j,active=r['active']=='1',requested=requested,limit=limit,pulse=test,reserve=budget))
    return dict(program=sha(Path(__file__)),source=sha(source),loader=sha(model/'finish/光学接口.py'),
        encoded_pose=sha(f.with_name(f.name+'.poses')),signal=sha(f.with_name(f.name+'.sensing')),view_choice=results,angles=room)
def trial(U,v,tag):
    area=U/v/'新策略/联试整程';p=area/'整程'/tag;model=area/'A/模型'
    path=BASE.parent/v/'地面';log=path/'整程'/(tag+'.json')
    out=inspect(U,p,model,p/'finish',p.with_name(tag+'-meter')/'camera','trajectory.csv',log)
    write(path/'观测重算'/(tag+'.json'),out)
    print(tag,'plans',len(out['view_choice']),'angles',len(out['angles']))
def pilot(U,name):
    m=U/'统一闭环/实验'/name/'模型'
    for f in sorted((OUT/'短段核对'/name).glob('*.json')):
        p=m.parent/f.stem/'记录';t=U/'统一闭环/来源'/read(f)['tag']
        out=inspect(U,t,m,p,p/'camera','trace.csv',f)
        write(OUT/'短段视野'/name/f.name,out)
        print(f.stem,len(out['angles']),[(x['center'],x['current'],x['mid'],x['available'],round(x['plan_cost_s'],4),x['hand_load_steps'])for x in out['view_choice']])
if __name__=='__main__':
    assert __debug__;U=Path(sys.argv[1]).resolve()
    if len(sys.argv)==3:pilot(U,sys.argv[2])
    else:trial(U,sys.argv[2],sys.argv[3])
