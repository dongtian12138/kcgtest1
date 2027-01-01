"""Only the optical renderer knows the physical pose. Verify the saved
measurement independently first, then compare to the actual loaded hand
and ring. Neither a successful estimate nor a grip proves installation.
"""
from 图像独立回读 import img,load
from 进度 import *
from 接触扇区 import get
from 外环角观测 import infer,period
from 扇区测量复查 import valid
import mujoco as mj

def evaluate(v,t,path=None):
    p,g,o=paths(v,t);m=cmodel(v)
    if path is None:
        x=p/'finish';sub=g;stem=x/'trajectory.csv';cam=g/'camera'
        q=read(o/'登记.json');driver=q['controller'];authority=spec(v)['assembly']
        output=o/'落指视角.json';recorded=sha(o/'登记.json')
        assert q['from_tray'] and (p/'result.json').is_file()
        pilot=False
    else:
        subj=D/v/path;x=sub=subj/'记录';stem=x/'trace.csv';cam=x/'camera';pilot=True
        doc=read(subj/'登记.json');recorded=sha(subj/'登记.json')
        assert not doc['scored']
        driver=doc['program']['program'];authority=doc['program']['optics']
        output=O/v/'测角核对'/('-'.join(Path(path).parts)+'.json')
    assert not (cam/'band.error').exists()
    assert authority['finish/外环角观测.py']==sha(HERE/'外环角观测.py')
    if not pilot:assert authority['finish/光学接口.py']==sha(m/'finish/光学接口.py')
    assert all(sha(cmodel('P56')/name)==sha(m/name)for name in ('data/surfaces.npz','twin/estimate.py','twin/route.py','twin/rays.py'))
    base=read(o/'登记.json')
    cfg=read(m/'finish/protocol.json')
    opt,=[r for r in cfg['inputs'].values()if r['tag']==base['scene']['condition']]
    noise=float(opt['camera'][0]);args=load('P56')
    empty=img(p/'pickup/depth.npz','fixture')
    receipts=[]
    file=cam/'band.jsonl'
    shots=[json.loads(line)for line in file.read_text().splitlines()]if file.exists()else[]
    for obs in shots:
        n=obs['slot'];tile=cam/f'band_{n}.npz'
        image={k:img(tile,k)for k in ('wrist','fixed')}
        measured=infer(empty,image,*args,noise=noise)
        assert measured==obs['measurement'] and obs['valid']==valid(measured,noise)
        assert not (cam/f'exposure_{n}.npz').exists()
        receipts.append(dict(slot=n,clock=obs['time'],sha=sha(tile),accepted=obs['valid'],estimate=measured,processing_s=obs['cost_s']))
    if path is None:
        from 封存 import reference_rows
        def readout(f,w):return reference_rows(v,t,f,w,0,10**8)
    else:
        def readout(f,w):return get(v,f,w)
    # All independent estimates above are complete. Only this second
    # stage has access to an encoder ground truth from the simulator.
    b=readout(sub/'2.f64',22);poses=readout(Path(str(stem)+'.poses'),31)
    s=readout(Path(str(stem)+'.sensing'),14)
    times=lines(Path(str(stem)+'.forces'))
    model=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));state=mj.MjData(model)
    def orientation(i):
        state.qpos[:]=poses[i,1:];mj.mj_kinematics(model,state)
        R=state.body('ring').xmat.reshape(3,3).T@state.body('frozen_hand').xmat.reshape(3,3)
        return float(np.degrees(np.arctan2(R[1,0],R[0,0]))%45.)
    assert len(poses)==len(b)
    for row in receipts:
        n=row['slot'];i=int(np.argmin(abs(poses[:,0]-row['clock'])))
        assert abs(poses[i,0]-row['clock'])<.51/7680.
        r=next(x for x in times if int(x['index'])==n)
        q=orientation(i);de=float(r['t1'])-row['clock']
        row.update(actual_phase=q,err=period(row['estimate']['phase']-q)if row['accepted']else None,offset=i,
          open_normal_N=b[i,4:17:6].tolist(),until_open_end_s=de,late=row['processing_s']>de)
        assert int(r['act'])==3 and de>=.749
        next_turn=next((x for x in times if int(x['index'])>n and int(x['act'])==6 and int(x['steps'])>0),None)
        if next_turn:
            j=int(next_turn['index']);j0=sum(int(x['steps'])for x in times if 0<=int(x['index'])<j)
            final=j0+int(next_turn['steps'])-1;mask=s[:,1]==j
            assert mask.any()and 0<j0<=final<len(poses)
            row.update(grasp=j,contact_phase=orientation(j0),end_phase=orientation(final),active_start_mm=float(next_turn['depth0']),
                  active_end_mm=float(next_turn['depth1']),actual_turn_deg=np.degrees(b[final,3]-b[j0,3]),
                  encoder_deg=s[mask,5][0]-s[mask,5][-1],clearance_or_touch_steps=int(np.any(b[j0:final+1,[9,15,21]]>0.,axis=1).sum()),
                  peak_N=b[j0:final+1,[19,13,7]].max(0).tolist())
    result=dict(t=t,v=v,beam=receipts,controller=driver,source=recorded,observer=sha(Path(__file__)),mode=base['scene']['condition'],
                camera=authority['finish/光学接口.py'],estimator=authority['finish/外环角观测.py'],pilot=pilot,score=False,
                camera_file=sha(file)if shots else None)
    write(output,result)
    print(v,t,(path or 'tray').split('/')[-1],[(r['slot'],r['estimate'].get('phase'),round(r['err'],4)if r['accepted']else None,
          round(r.get('contact_phase',-1),3),max(r['open_normal_N']),r['late'])for r in receipts])
if __name__=='__main__':assert __debug__;evaluate(*sys.argv[1:])
