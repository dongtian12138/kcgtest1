"""Offline integrity checks. These never run inside the motion controller."""
from pathlib import Path
import numpy as np
import pandas as pd

from branch.ready import require,read,canonical,sha,check,NAMES,inventory
from twin import records
from schedule import adaptive
from evaluate import score
from path import collect
import run,profiles,packets,cell


def pickup(path,scene):
    key=check(path)
    h=read(path/'prefix.json')
    ok=h['status']=='READY'
    expected={*NAMES,'prefix.json','identity.json'}|({'state.npz'} if ok else set())
    require(set(inventory(path))==expected and h['hz']==1920,'取件文件或步长')
    s=h['request']
    require(s['mode']==scene['mode'] and s['index']==scene['id'] and
            s['condition']==scene['condition'] and s['line'] is True and s['gravity']==(0. if scene['mode'].startswith(('zero_','iss_')) else -9.81),
            '地面带线来料与取件记录不同')
    require(scene['rule']=='sweep','所有供料均用同一盲扫策略')
    history,n,clock=records.history(path,1920)
    require(h['steps']==n and abs(h['time_s']-n/1920.)<1.e-6,'取件计时')
    frames=records.images(path,h['frames'],clock)
    records.trajectories(path,n,history,None,1920)
    require(history and ((history[-1]['stage']=='ready')==ok),'取件终态与轨迹不同')
    if ok:
        o=h['observations']['axis']
        require(set(o)=={'center','tilt','residual','radius','views'},'轴线观察字段')
        names=['socket'+str(i) for i in range(o['views'])]+['tray','fixture','before0','before1','proof0','proof1']+['hover'+str(k) for k in range(6)]
        require(o['views']>=1 and [x['name'] for x in h['frames']]==names and
                set(names)==set(frames),'相机用途或时序不同')
    return key,h


def entry(folder,record,key,h):
    root=folder/'start'
    expected={'entry.csv','packets.npz','live.mjb','arm.mjb','start.json','poses.npy','tap.npz','carry.npz'}
    require({p.name for p in root.iterdir()}==expected,'寻键记录缺件')
    a=read(root/'start.json')
    log=a['log']
    trial=a['case']
    rule=record['scene']['rule']
    settings=profiles.validate(record['settings']['seek'])
    require(a['prefix']==key and a['job']==run.recipe(rule,6.,settings,record['settings']['cell'],h['observations']['plan_roll_deg']),'接续位置或策略不一致')
    require(a['options']==dict(goal=6.,methods=[rule],geometry='native',fault='none',
        xy=False,trace=True,tuning=settings),'寻键配置与运行输入不同')
    require(trial['policy']=='packet_'+rule and trial['yaw_speed']==settings['rate'] and
        all(trial[k]==value for k,value in settings.items() if k not in ('rate','axis_shift_deg')),'执行参数不一致')
    recorded=log['kinematic_trials'][-1]
    requested=settings['axis_shift_deg']
    selected=trial['axis_shift_deg']
    entries=recorded['ledger']
    valid=[v for v in entries if v['result']=='OK'and min(v['elbow'])>=-1.]
    require(entries[0]['shift']==requested and 0.<=selected<=requested and recorded['selected']==selected and
            recorded['elbow']==log['elbow'] and any(x['shift']==selected and x['result']=='OK' and
            x['elbow']==log['elbow']and x['minimum_margin']>=.5 for x in entries),'全周运动分配不一致')
    require((selected==requested if len(entries)==1 else bool(valid) and selected==min(x['shift']for x in valid)),'可行弧选择差异')
    require(trial['image_x']==trial['image_y']==0.,'不应附加图像修正')
    require(trial['span']==a['job']['arc'] and trial['budget']==a['job']['budget'] and
            trial['travel']==a['job']['arc']+1., '执行的搜索弧或时间不同')
    import mujoco
    model=mujoco.MjModel.from_binary_path(str(root/'live.mjb'))
    cap=min(record['settings']['cell']['finger_cap_nm'],.060*240.*(.9*.30))*1e6
    require(np.allclose(model.actuator_forcerange[8:11],[-cap,cap],rtol=1e-13,atol=1.e-7),'手指传动参数不同')
    mu=record['settings']['cell']['ring_grip_mu']
    require(all(model.geom(k).friction[0]==mu for k in range(model.ngeom) if model.geom(k).name.startswith(("nut_bound","m3_grip_"))), '外圈接触摩擦不同')
    records.final_sample(root,log,1920)
    packets.validate(root,dict(choice=a['job'],input=trial,entry=log,reason=log['reason'],command=[0.,0.]))
    with np.load(root/'tap.npz') as tap, np.load(root/'packets.npz') as packet:
        x,y=packet['samples'],packet['actions']
        cols=list(tap['columns'])
        v=tap['values']
        require(v.shape==(len(x),len(cols)) and np.isfinite(v).all(),'诊断数量或数值')
        require(np.array_equal(v[:,cols.index('step')],8*(1+np.arange(len(x)))),'寻键拍号')
        for group,expected in [('encoder',x[:,3:9]),('packet',x[:,9:15]),('cmd',y[:,1:7])]:
            k=cols.index(group+'_x')
            require(np.array_equal(v[:,k:k+6],expected),'诊断与报文不同 '+group)
        require(np.array_equal(v[:,cols.index('stage')],y[:,0]),'状态记录不同')
    poses=np.load(root/'poses.npy',mmap_mode='r')
    count=int(log['ticks'])+960
    require(poses.shape==(count,31) and np.isfinite(poses).all() and
        np.max(abs(poses[:,0]-h['time_s']-np.arange(count)/1920))<2.e-7,'入键姿态时钟')
    with np.load(root/'carry.npz') as state,np.load(folder/'pickup/state.npz') as pre:
        require(np.array_equal(poses[0],pre['plant'][:31]) and
                abs(state['live'][0]-poses[-1,0]-1/1920)<1.e-7,'入键状态接续')
        with np.load(root/'packets.npz') as z:
            # At the end of the eighth substep, before setting the next target.
            q=poses[8:8+len(x)*8:8][:,[10,14,19]]
            require(np.array_equal(np.floor(q/(np.pi/1440.)+.5)*(np.pi/1440.),x[:,15:]),'三指编码器与物理姿态不同')
            d=mujoco.MjData(model)
            for raw,cmd in [(pre['plant'],z['config'][-4:-1]),(state['live'],y[-1,-3:])]:
                mujoco.mj_setState(model,d,raw,mujoco.mjtState.mjSTATE_INTEGRATION)
                require(np.array_equal(d.ctrl[8:11],cmd),'夹持指令接续不符')
        require(state['wire'].shape==(1280,) and np.isfinite(state['wire']).all(),'线缆记忆')
    return log


def finished(folder,record,report):
    p=folder/'finish'
    req=read(p/'request.json')
    from cable_view import steering_for
    with np.load(p/'cable_image.npz')as optical:
        steering=steering_for(optical,folder/'start')
    require(canonical(req['corridor'])==canonical(steering),'换抓通道与相机、编码器观测不同')
    actions=adaptive(**record['settings']['turn'])
    require(req['actions']==actions and req['sub']==record['sub'] and req['fast']==2 and
            req['model']==record['source']['finish/socket.bin'],'旋拧动作、频率或接触模型不同')
    require(req['initial']==sha(folder/'start/carry.npz') and req['insert']==15,'持件状态或载荷不同')
    end=read(p/'end.json')
    require(end['trace']==sha(p/'trajectory.csv'),'旋拧轨迹不同')
    if report['outcome']=='STOP_TRANSFER':
        require(end['result']==report['reason'] and end['result'] in
                ('no cable view','arm travel','no handoff','no thread acquisition','unresolved thread penetration','thread witness mismatch') and
                not (folder/'clearance.json').exists(),'接续中止记录不符')
        return
    if report['outcome']=='STOP_GUARD':
        require(end['result']==report['reason'] and end['result'] in
                ('guard released','rim unconfirmed','release not verified','insufficient grip reserve') and not (folder/'clearance.json').exists(),
                '保护退出标记不符')
        if end['result']=='insufficient grip reserve':
            v=pd.read_csv(p/'trajectory.csv.qualification')
            t=pd.read_csv(p/'trajectory.csv.preload')
            require(len(v)>0 and len(v)==len(t) and v.stop.iat[-1]==1 and not v.current.any() and
                    not t.accepted.any() and v.retry.sum()<=1,'三指牵引力复证记录不符')
        elif end['result']=='rim unconfirmed':
            g=pd.read_csv(p/'trajectory.csv.datum')
            require(len(g) and g.reject.iat[-1]>0,'触高未确认记录缺失')
        elif end['result']=='guard released':
            g=pd.read_csv(p/'trajectory.csv.events')
            require(len(g) and g.event.iat[-1]>0,'保护卸力标记缺失')
        return
    if report['outcome']=='STOP_RELIEF':
        log=pd.read_csv(p/'trajectory.csv.unload')
        require(end['result']=='relief incomplete' and not (folder/'clearance.json').exists()
                and not log.empty and log.invalid.iloc[-1]==1 and log.stage.iloc[-1]=='before',
                '卸载证据不足的中止记录不符')
        return
    if report['outcome']=='STOP_UNRESOLVED':
        tests=pd.read_csv(p/'trajectory.csv.preload')
        require(end['result']=='transfer inconclusive' and not (folder/'clearance.json').exists()
                and not tests.empty and int(tests.pause.iloc[-1])==1 and not tests.accepted.any(),
                '开指证据不足的中止记录不符')
        return
    if report['outcome']=='STOP_ROTATION':
        require(end['result']=='rotation exhausted' and not (folder/'clearance.json').exists(),
                '旋拧中止结论与原始记录不同')
        return
    require(canonical(score(folder))==canonical(report),'实际装配复核不同')
    # Reconstruct the timestamp and count of each physical sample. This also
    # compares both join points and the last state against the stored ledgers.
    poses,names,ends=collect(folder)
    require(len(poses)==report['steps']+1 and abs(poses[-1,0]-report['simulated_s'])<1.e-7,
            '整次积分步数或末时刻不同')
    station_ids={int(k.name.split('_')[-1]) for k in p.glob('trajectory.csv.at_*')}
    phases=pd.read_csv(p/'phases.csv')
    expected={i for i,a in enumerate(actions) if (a[0]==6 and phases.duration[i]>0) or
              (a[0]==9 and i and actions[i-1][0]==6)}
    require(station_ids==expected,'旋拧检查点集合不同')
    if 'resume_index' in req:
        i=req['resume_index']
        require(record['branch'] and i in station_ids and
                req['resume_sha']==sha(p/('trajectory.csv.at_'+str(i))),'检查点接续证据不符')
    else:
        require(not record['branch'],'接续来源不符')


def verify_run(folder,contents):
    require(contents(folder)==read(folder/'manifest.json'),'文件或内容摘要变化')
    record,report=read(folder/'input.json'),read(folder/'result.json')
    if 'summary.py' in record['source']:
        from summary import render
        require((folder/'summary.md').read_text(encoding='utf-8')==render(folder),'装配记录单与反馈不符')
    outcome=report['outcome']
    key,h=pickup(folder/'pickup',record['scene'])
    cfg=record['settings']['cell']
    require(cfg==cell.validate(cfg) and h['request']['cell']==cfg, '工装记录不符')
    origin=record.get('from_grasp')
    if origin is not None:
        require(isinstance(origin,str) and origin==key and not record['reuse'] and bool(record['parent'])
                and h['status']=='READY','原抓取交接记录不符')
    if h['status']!='READY':
        require(outcome=='STOP_PICKUP' and report['reason']==h['status'] and
                not (folder/'start').exists() and not (folder/'finish').exists(),'取件中止记录不符')
        return outcome
    if record.get('pickup_only'):
        require(outcome=='GRASP_READY' and not record['entry_only'] and
                not (folder/'start').exists() and not (folder/'finish').exists() and
                not record['reuse'] and origin is None,'仅取件记录不符')
        return outcome
    if outcome=='STOP_ROUTE':
        p=folder/'start'
        screen=read(p/'screen.json')
        require({f.name for f in p.iterdir()}=={'screen.json'} and not (folder/'finish').exists() and
                key==screen['prefix'] and screen['report']==report['route'] and
                screen['job']==run.recipe(record['scene']['rule'],6.,record['settings']['seek'],cfg,h['observations']['plan_roll_deg']) and
                report['reason']==report['route']['result']!='OK','行程检查中止记录不符')
        return outcome
    log=entry(folder,record,key,h)
    if log['reason']!='DEPTH':
        require(outcome=='STOP_KEY' and report['reason']==log['reason'] and
                not (folder/'finish').exists(),'寻键中止记录不符')
        return outcome
    require(contents(folder,('pickup','start'))==read(folder/'prefix-lock.json'),'持件记录不一致')
    if outcome=='CHECKPOINT':
        require(record['entry_only'] and not (folder/'finish').exists(),'接续点记录不符')
    else:
        require(not record['entry_only'],'未请求后段积分')
        finished(folder,record,report)
    return outcome
