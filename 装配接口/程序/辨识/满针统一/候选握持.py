"""Group unscored same-origin branches by actual controller identity.
No use by any launcher or simulator. Distinguish the setup-only change.
"""
from 法兰间距 import *
from 未确认角程 import demand
from 终检视角 import prepared
from 退腕复验 import gap
from 控制身份 import identity,registered
from 起握与换面 import confirm
from 分支复查 import audit
from 视觉落指 import files
def roster():
    return [
     ('P56','同抓/seal_mode/ready_load/C_L01_193_198'),
     ('P58','同抓/indexed_seal+traction_view/ready_load/C_L03_193_198'),
     ('P55','同抓/seal_mode+phase_grid/ready_load/C_L05_208_213'),
     ('P60','同抓/phase_grid/sector_load/C_L09_208_213'),
     ('P57','同抓/indexed_seal+phase_grid+phase_grid/ready_load/C_L13_268_273'),
     ('P59','同抓/confirmed_seal/sector_load/C_L17_208_228')]
def case(v,s,target='P65'):
    path=O/v/(s+'.json')
    if not path.exists():return
    u=D/v/s/'记录';source=u.parent/'登记.json'
    q=read(path);e=q['entry'];t=e['case']
    b=read(u/'receipt.json');c=spec(target);build=c['assembly']
    assert e==read(source)and b['registration']==sha(source)and sha(u/'receipt.json')==q['receipt']
    assert not any(a['scored']for a in [q,e,b]) and not read(u/'run.json')['warnings']
    assert spec(v)['baseline']==c['baseline']
    actual=confirm(v,e['candidate'],e['program'])
    assert actual['driver']==build['finish/continuous.cpp']
    assert actual['command']==build['control/load_guard.hpp']
    assert actual['view']['finish/外环角观测.py']==build['finish/外环角观测.py']
    same=identity(v,e['program'])==registered(target)
    assert same==(e['candidate'] in ('ready_load','rebound_lift'))
    if not same:
        assert e['candidate']=='sector_load'
        before=files(cmodel(v),e['candidate'])['finish/光学接口.py']
        assert prepared(before)==(cmodel(target)/'finish/光学接口.py').read_text()
    x=get(v,u/'2.f64',22);h=get(v,u/'thread.f64',18);a=get(v,u/'trace.csv.guard',78)
    assert len(x)==len(h)==q['steps'] and not q['scored']
    detail=audit(v,u,x,q)
    # Retain all earlier attempts if a second or third turn was needed.
    authorization=[p for p in lines(u/'trace.csv.regrasp') if int(p['release'])]
    assert len(authorization)<=1 and bool(authorization)==q['open']
    approved=int(authorization[0]['turn'])if authorization else None
    turns=[]
    for r in q['grips']:
        if r['mode']!=6:continue
        j=r['index'];g=demand(a,j)
        turns.append(dict(j=j,bearing=g,net_deg=r['relative_deg'],mm=r['advance_mm'],
            seat_max_N=r['max_stop'],turn_peak_N=r['hand_peak_N']))
    work=hold=None;geom=[]
    if approved is not None:
        ss=[p for p in lines(u/'trace.csv.qualification')if int(p['turn'])==approved]
        assert len(ss)==1;z=ss[0]
        assert int(z['current'])and int(z['challenge_n'])==600 and int(z['above_work'])
        assert float(z['actual_work_J'])>float(z['required_J'])
        seen=max(float(z[k])for k in ('approach_peak_Nm','pulse_peak_Nm'))
        assert seen>float(z['required_Nm'])and float(z['balanced_capacity'])>=.55
        work=dict(turn=approved,packets=int(z['challenge_n']),measured_mJ=1000.*float(z['actual_work_J']),
           required_mJ=1000.*float(z['required_J']),measured_Nm=seen,required_Nm=float(z['required_Nm']),
           already_before=float(z['approach_peak_Nm'])>float(z['required_Nm']))
    if q['held3']:
        close=lines(u/'trace.csv.departure')[-1]
        assert close['observed']=='CLEAR' and int(close['packets'])==720 and float(close['min_motion_mm'])>=38.9
        assert not x[-23040:,[4,10,16,21,15,9]].any()
        assert (h[-23040:,13]==128).all() and (h[-23040:,[9,10,14]]>0.).all()
        hold=dict(steps=23040,pin_min=int(h[-23040:,13].min()),seat_min_N=h[-23040:,10].min(),
           thread_min_N=h[-23040:,9].min(),withdrawn_mm=float(close['min_motion_mm']))
    for row in lines(u/'trace.csv.transfer_state'):
        if int(row['hit'])<=0:continue
        j=int(row['index'])-1
        dest=O/v/'松力轨迹'/('-'.join(Path(s).parts)+'_'+str(j)+'_有限面.json')
        if not dest.exists():gauge(v,t,s,j)
        rec=read(dest)
        assert rec['pilot']==sha(path)and rec['input']==sha(source)
        assert rec['geometry']==sha(HERE/'有限面间隙.hpp')and rec['observer']==sha(HERE/'法兰间距.py')
        i=int(rec['tick'])-int(a[0,0])+round(a[0,3]*7680)-1
        exact=[]
        if any(rec['closest_pairs']):
            m=mj.MjModel.from_binary_path(str(paths(v,t)[0]/'start/live.mjb'));d=mj.MjData(m)
            load(m,d,paths(v,t)[0]);pos=get(v,u/'trace.csv.poses',31)
            for f,ids in enumerate(rec['closest_pairs']):
                if not ids:exact.append(None);continue
                at=i+round(rec['at_min_ms'][f]*7.68)-1
                euc=gap(m,d,pos[at,1:],ids)
                assert abs(euc-rec['signed_mm'][f])<2.e-6
                exact.append(euc)
        geom.append(dict(turn=j-2,window=sha(dest),min_mm=rec['signed_mm'],checked_mm=exact,overlap=rec['geometry_steps']))
    view=[]
    plan=u/'camera/view_plan.jsonl'
    if plan.is_file():
        for y in map(json.loads,plan.read_text().splitlines()):
            assert ('startup_s' in y)==same
            view.append(dict(action=y['action'],startup_s=y.get('startup_s'),selection=y['selection'],cost_s=y['cost_s']))
    clean=detail['unobstructed'] and not detail['alerts_count'] and bool(work and hold) and not any(r['overlap']for r in geom)
    print(t,e['candidate'],q['steps'],approved,clean,np.round(q['peak'],2),round(hold['seat_min_N'],3)if hold else None)
    return dict(**detail,t=t,v=v,source=s,exact_setup=same,digest=identity(v,e['program']),driver=actual['driver'],
       observer=sha(path),activation=sha(source),first=e['start'],steps=len(x),turns=turns,geometry=geom,plan=view,
       approval=work,physical=hold,unscored=True,local_clean=clean,peak_N=q['peak'],mean100_N=q['mean100'])
def generate():
    rows=[z for z in (case(*pair)for pair in roster())if z]
    dst=O/'P65';assert len({z['t']for z in rows})==len(rows)
    write(dst/'开发短段.json',dict(reader=sha(Path(__file__)),fixture_screen=sha(HERE/'分支复查.py'),
        target=registered('P65'),main_trial=False,rows=rows))
    out=['# 满针候选控制的短段核对','',
     '仅统计已结束并复核过的动作断点试验。各次分别重置，从表中的起始动作到终点连续求解。这些结果不进入从托盘开始的任何整程成绩。','',
     '各次旋进程序、握压和外环观测程序分别核对。标作“未预热”的两组采用相同的控制和相机决策，唯一程序差异是未提前初始化遮挡计算资源。原始控制摘要分开保留。','',
     '| 条件 | 首动作 | 初始化 | 连续步 | 开手对应正旋 | 三指对插头合力峰 N | 最高 100 ms 均值 N | 末 3 秒止口最低 N | 法兰步 / 手线条 | 末段 |',
     '|---|---:|---|---:|---:|---|---:|---:|---:|---|']
    for z in rows:
        loc='../'+z['v']+'/'+z['source']+'.json'
        p=z['physical'];w=z['approval']
        out.append('| '+' | '.join([f"[{z['t']}]({loc})",str(z['first']),'预热'if z['exact_setup']else '未预热',f"{z['steps']:,}",
           str(w['turn'])if w else '—',' / '.join(f'{x:.2f}'for x in z['peak_N']),f"{max(z['mean100_N']):.2f}",
           f"{p['seat_min_N']:.2f}" if p else '—',f"{z['fixture_steps']} / {z['wire_rows']}",'通过' if z['local_clean'] else '未通过'])+' |')
    out+=['','末段要求原许可和独立测功通过、撤手后持续 23,040 步保持、128 对持续承载且没有报警、法兰干涉和手碰线束记录。卸力窗口另按有限形状抽查负间距。','',
        '[逐抓压力、做功、几何和保持数据](开发短段.json) · [握压选择依据](角程复算.csv) · [原始条件](配对条件.json)']
    (dst/'开发短段.md').write_text('\n'.join(out)+'\n')
if __name__=='__main__':assert __debug__;generate()
