"""Cheap counterexamples before any new roll-out. Offline only, no MuJoCo.
Extractors may use ground truth for auditing. The veto rules use votes only.
The static comparison is conditional on the chosen contact family and loads.
"""
from pathlib import Path
import json,csv,hashlib,sys,math,argparse,time
ad=Path(__file__).resolve().parents[1]
e=ad/'验证/L定版';work=e/'快速筛查'
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def table(p):
    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def write(p,data):
    p.parent.mkdir(exist_ok=True,parents=True);w=p.with_suffix('.part')
    w.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1)+'\n');w.replace(p)
def datatable(p,rows):
    p.parent.mkdir(exist_ok=True,parents=True);w=p.with_suffix('.part')
    with w.open('w',encoding='utf-8-sig',newline='')as f:
        wr=csv.DictWriter(f,list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
    w.replace(p)
def extract(r):
    import numpy as np
    tag=r.name;f=r/'finish';m=r.with_name(tag+'-meter')
    result=read(r/'result.json')
    if not (f/'trajectory.csv.forces').is_file()or not (f/'trajectory.csv.policy').is_file():return
    summary=read(m/'summary.json');manifest=read(r/'manifest.json')
    assert summary['evidence_sha']==sha(r/'result.json')
    h=summary['stages']['finish']['file_sha256']
    assert h==sha(m/'2.f64')
    source={}
    def get(name):
        filename='finish/trajectory.csv.'+name
        src=r/filename
        assert sha(src)==manifest[filename]
        source[name]=manifest[filename]
        return table(src)
    diary=[a for a in get('forces')if int(a['index'])>=0]
    obs={int(x['index']):x for x in get('policy') if x['record']=='turn'}
    dat=[x for x in get('datum')if int(x['success'])]
    u=np.memmap(m/'2.f64','<f8','r').reshape(-1,22)
    assert len(u)==sum(int(d['steps'])for d in diary)
    # The original contact meter reports synchronized, signed ring-axis
    # moments in N mm. Never add maxima from different times.
    physical=f/'m2_steps.f64'
    assert sha(physical)==manifest['finish/m2_steps.f64']
    coords=np.memmap(physical,'<f8','r').reshape(-1,18);assert len(coords)==len(u)
    source['m2_steps']=manifest['finish/m2_steps.f64']
    series=(u[:,8]+u[:,14]+u[:,20])*.001
    acc=np.r_[0.,np.cumsum(series)]
    def avg(a,b,period):
        n=round(period*7680/1000)
        return float(np.max((acc[a+n:b+1]-acc[a:b+1-n])/n)) if b-a>=n else None
    data=[];pos=0
    for action in diary:
        i=int(action['index']);size=int(action['steps']);end=pos+size
        if action['act']=='6' and size>0:
            control=obs.get(i,{})
            assert pos>0 and abs(float(action['t0'])-u[pos-1,0])<1.e-6 and abs(float(action['t1'])-u[end-1,0])<1.e-6
            assert abs(float(action['depth0'])-coords[pos,16])<1.e-6
            if end<len(coords):depth1=float(coords[end,16])
            else:
                import mujoco as mj
                model=mj.MjModel.from_binary_path(str(r/'start/live.mjb'));state=mj.MjData(model)
                with np.load(f/'carry.npz',allow_pickle=False)as ref:mj.mj_setState(model,state,ref['live'],mj.mjtState.mjSTATE_INTEGRATION)
                mj.mj_kinematics(model,state);s0=state.body('socket')
                depth1=-float((state.body('instrumented_tool').xpos-s0.xpos)@s0.xmat.reshape(3,3)[:,2])
            assert abs(u[end-1,3]-float(action['spin1']))<1.e-7
            prev=next((x for x in reversed(dat)if int(x['index'])<i),None)
            later=next((x for x in dat if int(x['index'])>i),None)
            lift=float(prev['observed'])-float(later['observed'])if prev and later else None
            shared_turns=[j for j in obs if prev and later and int(prev['index'])<j<int(later['index'])]
            single=shared_turns==[i]
            row=dict(turn=i,command=float(control['command_deg'])if control else None,
                wrist_deg=float(control['wrist_deg'])if control else None,
                wrist_mm=float(control['axial_mm'])if control else None,
                first_registration=int(prev['index'])if prev else None,following_registration=int(later['index'])if later else None,
                raw_rim_feed_mm=lift if single else None,turns_between_registers=len(shared_turns) if prev and later else None,prior_register_N=float(prev['axial_N'])if prev else None,
                next_register_N=float(later['axial_N'])if later else None,
                steps=size,torque100=avg(pos,end,100),torque20=avg(pos,end,20),torque_max=float(series[pos:end].max()),
                depth0=float(action['depth0']),depth1=depth1,
                actual_feed_mm=depth1-float(action['depth0']),
                actual_joint_deg=math.degrees(u[end-1,3]-u[pos-1,3]),
                thread_normal_high_N=float(action['max_thread']),stop_normal_high_N=float(action['max_stop']))
            data.append(row)
        pos=end
    out=dict(tag=tag,status=result['outcome'],ring_meter=h,original_sources=source,manifest=sha(r/'manifest.json'),
          result=summary['evidence_sha'],reference_hz=7680,torque20_exact_ms=154*1000./7680,torque100_exact_ms=100.,
          case_key=read(m/'registration.json')['case'],interpretation='audit only. No sensor or simulator values are fed back.',peak_Nm=float(series.max()),torque_100ms_Nm=avg(0,len(u),100),
          torque_20ms_Nm=avg(0,len(u),20),turns=data,script=sha(Path(__file__)),score_changed=False)
    write(work/'原记录'/(tag+'.json'),out)
def ceiling(radius,angle,mu,k,motor=3.888):
    # Force components in the radial/axial contact plane: N>=0, V, W
    # with hypot(V,W)<=mu*N. Approximate drive demand=A*N-B*V, and
    # torque credit R*W+k*(N*sin(alpha)+V*cos(alpha)).
    # Find a dual coefficient with credit <= coefficient * drive.
    s,c=math.sin(angle),math.cos(angle)
    jr=.16282+(.0054 if angle else 0.);jz=.07803
    a=jr*c-jz*s;b=jr*s+jz*c
    if a<=mu*b:return None
    def slack(x):return x*a-k*s-mu*math.hypot(radius,x*b+k*c)
    lo=0.;hi=1.
    while slack(hi)<0:hi*=2
    for _ in range(80):
        mid=.5*(lo+hi)
        if slack(mid)<0:lo=mid
        else:hi=mid
    assert slack(hi)>=0 and slack(hi)<1.e-9
    # Independent primal check at the tangent of the Coulomb disk.
    z=math.hypot(radius,hi*b+k*c);v=mu*(hi*b+k*c)/z;w=mu*radius/z
    force=motor/(a-b*v)
    assert abs(force*(radius*w+k*(s+c*v))-hi*motor)<1.e-10
    return 3*motor*hi
def mechanical():
    slow=ad/'验证/三次/慢速载荷'
    rows=table(slow/'边界对照.csv')
    result=[]
    for key,project in [('C','J599-S3'),('TE','TE-D38999-J35-M3')]:
        cfg=read(ad.parent/project/'模型/spec.json')
        R=cfg['shell']['ring_out']*.001
        for v in rows:
            if v['model']!=key:continue
            k=float(v['axial_k_mm'])*.001
            f=float(v['mu_finger']);load=float(v['effort_at_mean_lock_Nm'])
            cyl=ceiling(R,0.,f,k);chamfer=ceiling(R,.29,f,k)
            result.append(dict(model=key,model_radius_m=R,G_MPa=float(v['G_MPa']),mu_thread=float(v['mu_thread']),
                mu_finger=f,nominal_motor_cap_Nm=3.888,mean_phase_Nm=load,upper_phase_Nm=float(v['effort_at_peak_lock_Nm']),
                axial_credit_m=k,cylinder_credit_Nm=cyl,bevel_credit_Nm=chamfer,
                cylinder_margin_Nm=cyl-load,bevel_margin_Nm=chamfer-load))
    assert len(result)==18
    return result
def compare(evidence=e,allow=None):
    # Re-evaluate logical combinations only. No new contact trajectory,
    # feedback path, hypothetical score, or real-world prediction.
    legacy=read(evidence/'许可路径/M2对照.json')['examples']
    assert len(legacy)==32
    new=[read(x)for x in sorted((evidence/'许可路径').glob('*_L*.json'))if allow is None or x.stem in allow]
    def select(a):
        return [x for x in a['windows']if x['approved']]
    yes=[select(z)[-1]for z in legacy if z['held_min_N']>0.]
    bad=[(z['case'],select(z)[-1])for z in new if z['approved'] and z['seat_ever']is False and z['held_max_N']==0.]
    assert len(yes)==32
    tests=[('原末端逻辑',lambda x:True),('两路必须同时满足',lambda x:x['lever_branch']and x['work_branch']),
           ('要求提前遇阻',lambda x:x['early'])]
    return [dict(rule=k,original_32_kept=sum(bool(test(x))for x in yes),
          original_32_rejected=sum(not test(x)for x in yes),already_approved_unsupported=len(bad),
          still_unsupported=[name for name,x in bad if test(x)],
          missing_formal_retest=sum(not x['support_retest'] for x in yes),
          no_formal_retest_in_unsupported=[name for name,x in bad if not x['support_retest']])for k,test in tests]
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--extract',nargs='+',type=Path,help='original trial directories for optional one-time extraction')
    ap.add_argument('--published',action='store_true')
    ap.add_argument('--only-extract',action='store_true')
    ap.add_argument('--write',action='store_true');a=ap.parse_args()
    if not __debug__:raise SystemExit('verification requires assertions')
    t0=time.perf_counter()
    for r in a.extract or []:extract(r.resolve())
    if a.only_extract:return
    t=time.perf_counter()
    allow=set(read(e/'统计.json')['data'])if a.published else None
    votes=compare(allow=allow);geom=mechanical()
    turns=[]
    for q in sorted((work/'原记录').glob('*_L*.json')):
        if allow is not None and q.stem not in allow:continue
        f=read(q);assert not f['score_changed']
        if f['turns']:turns.append(dict(name=f['tag'],status=f['status'],all_100ms=f['torque_100ms_Nm'],**f['turns'][-1]))
    for row in votes:print(row['rule'],row['original_32_rejected'],'historical rejected, misses',row['still_unsupported'])
    for v in geom:
        if v['G_MPa']==1. and v['mu_thread']==.12:
            print(v['model'],'smooth cylinder / bevel / requested nominal, N m',*(round(v[k],4)for k in ('cylinder_credit_Nm','bevel_credit_Nm','mean_phase_Nm')))
    for q in turns:print(q['name'],'last turn',q['turn'],'wrist mm',q['wrist_mm'],'ring deg / feed mm / peak 100 ms N m',*(round(q[k],5)if q[k]is not None else '-'for k in ['actual_joint_deg','actual_feed_mm','torque100']))
    if a.write:
        evidence={path.name:sha(path)for path in sorted((e/'许可路径').glob('*.json'))if allow is None or path.stem in allow or path.stem=='M2对照'}
        manifests={path.name:sha(path)for path in sorted((work/'原记录').glob('*.json'))if allow is None or path.stem in allow}
        write(work/'判据对照.json',dict(program=sha(Path(__file__)),tests=votes,vote_files=evidence,
            summaries=manifests,rescored=False,scope='Fixed decision packets. No new pass rate, trajectory, or simulation outcome.'))
        datatable(work/'轴对称转矩.csv',geom);datatable(work/'末次旋进.csv',turns)
    print('extract s %.4f, cached comparison s %.4f'%(t-t0,time.perf_counter()-t))
if __name__=='__main__':main()
