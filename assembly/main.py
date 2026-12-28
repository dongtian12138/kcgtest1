"""一条仿真命令，从托盘到松手。只读已封存的运行可以做报文重放或接续试验。"""
import os
from pathlib import Path
import argparse, hashlib, json, sys, time, shutil, tomllib, math
from datetime import datetime

HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME/'finish'))
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'

import numpy as np
import profiles, run, cell
from branch.ready import require, read, save, canonical, check, capture
from start import begin
from drive import drive
from schedule import adaptive
from path import summarize
from clear import audit
from evaluate import score

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def contents(p,dirs=None):
    roots=[p] if dirs is None else [p/a for a in dirs]
    return {str(k.relative_to(p)):digest(k) for root in roots for k in sorted(root.rglob('*'))
            if k.is_file() and k!=p/'manifest.json'}

def plan(path):
    cfg=tomllib.loads(path.read_text(encoding='utf-8'))
    cfg['cell']=cell.validate(cfg.get('cell',{}))
    require(set(cfg)=={'seek','turn','cell'},'设置文件应包括 seek 与 turn，可另设 cell')
    name=cfg['seek'].pop('profile','glide')
    require(name in ('glide','listen'),'控制器需为 glide 或 listen')
    cfg['seek']=profiles.select(name,**cfg['seek'])
    from inspect import signature
    try:
        q=signature(adaptive).bind(**cfg['turn'])
        q.apply_defaults()
    except TypeError as exc:
        raise ValueError('无法识别的旋进选项 '+str(exc)) from exc
    cfg['turn']=q=dict(q.arguments)
    for key,value in q.items():
        require(type(value) in (int,float) and math.isfinite(value) and value>=0,key)
    require(type(q['steps']) is int and q['steps']>0 and q['tests']>=1 and
            q['rate']>0 and q['span']>0 and q['clearance']>0 and q['settle']>0,'动作配置')
    actions=adaptive(**q)
    require(all(2<=len(r)<=24 and r[1]>0 for r in actions),'动作表无效')
    return cfg,actions

def validate_grasp(src,previous,cfg,scene):
    # Only the pickup can be inherited. The controller from contact on may
    # be new; check the actual compiled pickup and its complete input set.
    from inspection import pickup
    require(previous['scene']==scene, '来料、理线或观测条件有变化，请从托盘开始')
    saved=read(src/'manifest.json')
    for item in ('input.json','result.json'):
        require(saved.get(item)==digest(src/item),'上游输入或结论未封存')
    actual=contents(src,('pickup',))
    require(actual=={k:v for k,v in saved.items() if k.startswith('pickup/')}, '抓取存档有变动')
    tag,h=pickup(src/'pickup',scene)
    require(h['status']=='READY', '原记录没有可继续的抓取状态')
    require(h['request']['cell']==previous['settings']['cell']==cfg['cell'],
            '工装、行程、时限或驱动改变，请从托盘开始')
    require(run.verify_prefix(src/'pickup')[1]==tag, '原版取件程序或状态与当前不符')
    return tag


def save_seam(p):
    save(p/'prefix-lock.json',contents(p,('pickup','start')))

def copy_seam(src,dst,cfg,scene):
    require(read(src/'prefix-lock.json')==contents(src,('pickup','start')),'取件或入键文件不完整')
    k,_=run.verify_prefix(src/'pickup')
    require(k['request']['cell']==cfg['cell'],'工装、搜索范围或前段驱动改变，请从托盘复跑')
    s=read(src/'start/start.json')
    require(k['request']['index']==scene['id'] and k['request']['mode']==scene['mode'] and
            k['request']['condition']==scene['condition'],'取件条件发生变化，请重新运行')
    require(s['prefix']==check(src/'pickup') and s['options']['tuning']==cfg['seek'] and
            s['log']['reason']=='DEPTH' and s['job']['method']==scene['rule'],'持件状态不适用于当前动作')
    for n in ('pickup','start'):shutil.copytree(src/n,dst/n)
    return s['log']

def done(p,report):
    save(p/'result.json',report)
    from summary import render,LABEL as label
    (p/'summary.md').write_text(render(p),encoding='utf-8')
    save(p/'manifest.json',contents(p))
    code=report['outcome']
    print('结论',code,label.get(code,'中止，尚未完成装配'),'\n查看记录',p/'summary.md',flush=True)
    if 'reason' in report:print(report['reason'])
    if 'hold' in report:
        history=report['contact_history']
        print('重新测量导向 %d 次，解卡 %d 次，交接 %.2f mm，旋进 %d 段'%(
              history['guide_retries'],history['bypass_attempts'],report['handoff_mm'],report['n_turns']))
        missing=[k for k,v in report['checks'].items() if not v]
        if missing:print('未确认项目',', '.join(missing))
        print('螺母净转 %.2f°，撤手后深度 %.4f mm，末三秒止口最小合力 %.3f N'%(
              report['net_nut_deg'],report['final_depth_mm'],report['hold']['stop_normal_sum_N'][0]))
    return report

def verify(p):
    from inspection import verify_run
    result=verify_run(p,contents)
    print('文件、已执行阶段的输入和结论核对通过。重新求解动力学和净空请从头运行。')
    print(result)


def launch(args):
    t=time.perf_counter()
    p=args.out.expanduser().resolve()
    branch=args.branch.resolve() if args.branch else None
    require(not (branch and args.entry_only),'接续旋入动作时不能选择只做前段')
    if branch:args.reuse=branch
    grasp=args.from_grasp
    resume=args.reuse or grasp
    require(not (resume and args.pickup_only), '只做取件时请从托盘开始')
    if resume:
        src=resume.expanduser().resolve()
        require(not p.is_relative_to(src),'输出目录不能在原始结果中')
        if args.reuse:
            verify(src)
            require((src/'prefix-lock.json').is_file(), '原运行未完成寻键，请用 --from-grasp 或从托盘开始')
        previous=read(src/'input.json')
        mode=previous['scene']['mode']
        if args.id is None:args.id=previous['scene']['id']
        if args.condition is None:args.condition=previous['scene']['condition']
        if args.supply is None:args.supply=mode.split('_')[1]
        if args.no_guide is None:args.no_guide=not mode.endswith('_dress')
        if args.sub is None:args.sub=previous['sub']
    if args.id is None:args.id=1864
    if args.condition is None:args.condition='standard'
    if args.supply is None:args.supply='uniform'
    if args.sub is None:args.sub=4
    if args.settings is None and resume:
        cfg=previous['settings']
        actions=adaptive(**cfg['turn'])
    else:
        cfg,actions=plan(args.settings or HOME/'settings.toml')
    for key in ('seek_n','rate'):
        value=getattr(args,key)
        if value is not None:
            require(not args.reuse, '调整寻键压力或速度时应使用 --from-grasp，或从托盘开始')
            cfg['seek'][key]=value
    cfg['seek']=profiles.validate(cfg['seek'])
    if args.hold_nm is not None:
        require(math.isfinite(args.hold_nm) and args.hold_nm>=0., '卸力扭矩应为有限非负数')
        require(not (args.entry_only or args.pickup_only),'调整卸力扭矩时需要执行旋进段')
        cfg['turn']['hold_nm']=args.hold_nm
        actions=adaptive(**cfg['turn'])
    require(0<=args.id<2048,'场景编号可选 0 至 2047')
    mode='earth_'+args.supply+('' if args.no_guide else '_dress')
    # No supply information or identity is used to set the route.
    rule='sweep'
    scene=dict(id=args.id,mode=mode,condition=args.condition,rule=rule)
    source_key=validate_grasp(src,previous,cfg,scene) if grasp else None
    p.mkdir(parents=True,exist_ok=False)
    print('地面带线装配仿真',scene,'\n写入',p,flush=True)
    print('寻键目标 %.3g N，角速目标 %.3g°/s，线束允许扭角假设 ±%.3g°。仅供仿真。'%(
          cfg['seek']['seek_n'],cfg['seek']['rate'],cfg['cell']['cable_turn_deg']),flush=True)
    ids={str(k.relative_to(HOME)):digest(k) for root in ['control','physics','twin','branch','challenge','finish','data']
         for k in sorted((HOME/root).iterdir()) if k.is_file()}
    ids.update({k.name:digest(k) for k in HOME.glob('*.py')})
    if args.reuse:
        require(all(previous['source'].get(k)==v for k,v in ids.items()
            if not k.startswith('finish/') or k=='finish/start.py'),'取件或寻键源码与原始记录不一致')
    save(p/'input.json',dict(scene=scene,settings=cfg,source=ids,sub=args.sub,policy=args.policy,reuse=bool(args.reuse),
        branch=bool(branch),entry_only=args.entry_only,pickup_only=args.pickup_only,
        from_grasp=source_key,parent=digest(src/'manifest.json') if resume else None))
    setup=time.perf_counter()-t
    try:
        if args.reuse:
            print('校验并接续同一持件状态')
            e=copy_seam(args.reuse.resolve(),p,cfg,scene)
        else:
            if grasp:
                print('1  恢复同一抓取、试提与搬运，重新求解接触和寻键')
                shutil.copytree(src/'pickup',p/'pickup')
                require(check(p/'pickup')==source_key,'抓取状态复制不完整')
            else:
                print('1  由托盘开始，提取圆口和托盘中心，试提与搬运')
                capture(p/'pickup',args.id,mode,args.condition,cfg['cell'])
            meta=read(p/'pickup/prefix.json')
            if meta['status']!='READY':
                return done(p,dict(outcome='STOP_PICKUP',reason=meta['status']))
            if args.pickup_only:
                return done(p,dict(outcome='GRASP_READY',reason='已抓取并移至接近位，尚未接触寻键'))
            print('2  低压往返寻键，卸力时先减速，再按实测位移试插')
            e=begin(p/'pickup',p/'start',profile=cfg['seek'],rule=rule)
        if 'screen' in e:
            return done(p,dict(outcome='STOP_ROUTE',reason=e['reason'],route=e['screen']))
        if e['reason']!='DEPTH':
            return done(p,dict(outcome='STOP_KEY',reason=e['reason']))
        save_seam(p)
        prefix=time.perf_counter()-t
        if args.entry_only:
            return done(p,dict(outcome='CHECKPOINT',reason='用户选择只生成可接续状态'))
        print('3  柔顺交接，真实牙面接触、游隙和棘齿，换抓旋进与撤手')
        drive(p/'start',p/'finish',actions,fast=2,sub=args.sub,policy=args.policy,branch=branch/'finish' if branch else None)
        computed=time.perf_counter()-t
        print('4  回放检查，逐步覆盖手与法兰、线缆位置，另核机械臂采样路径')
        np.savez_compressed(p/'path.npz',**summarize(p))
        from earlier import inspect
        save(p/'early.json',inspect(p))
        save(p/'clearance.json',audit(p,branch))
        report=score(p)
        save(p/'timing.json',dict(setup_s=setup,prefix_s=prefix,through_release_s=computed,
            review_s=time.perf_counter()-t-computed,includes_reuse=bool(resume)))
        return done(p,report)
    except Exception as err:
        end=p/'finish/end.json'
        if end.is_file() and isinstance(err,RuntimeError) and read(end)['result']==str(err):
            if str(err)=='rotation exhausted':
                return done(p,dict(outcome='STOP_ROTATION',reason='达到动作预算，尚未确认旋紧和撤手'))
            if str(err) in ('arm travel','no handoff','unresolved thread penetration','thread witness mismatch'):
                return done(p,dict(outcome='STOP_TRANSFER',reason=str(err)))
        save(p/'incomplete.json',dict(message=str(err),status='UNVERIFIED'))
        raise

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument('--policy',choices=('D',),default='D',help='D 仅将 R 的反转辨识与换抓轴向参考移入 A')
    cli.add_argument('--id',type=int,help='来料与扰动编号 0–2047，默认 1864')
    cli.add_argument('--settings',type=Path,help='配置文件，默认 settings.toml')
    cli.add_argument('--out',type=Path,default=HOME/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'),help='新目录，已有档案不会被覆盖')
    cli.add_argument('--seek-n',type=float,help='只改变扫动时的目标轴力 N')
    cli.add_argument('--hold-nm',type=float,help='卸去轴力时维持的正向扭矩目标 N·m')
    cli.add_argument('--rate',type=float,help='只改变寻键转速目标 °/s')
    reuse=cli.add_mutually_exclusive_group()
    reuse.add_argument('--from-grasp',type=Path,help='接续抓取后的接近位，重新求解寻键和后续动作')
    reuse.add_argument('--verify',type=Path,help='只读核验一次已完成的运行')
    reuse.add_argument('--reuse',type=Path,help='从本机已验证的同条件持件状态接续')
    reuse.add_argument('--branch',type=Path,help='从同一构建最后一个共用动作起点继续')
    until=cli.add_mutually_exclusive_group()
    until.add_argument('--pickup-only',action='store_true',help='只抓取、试提、搬运，留供多次寻键对照')
    until.add_argument('--entry-only',action='store_true',help='仅生成旋拧前检查点')
    supply=cli.add_mutually_exclusive_group()
    supply.add_argument('--offset',type=float,help='仅用于生成场景的名义相对角，度。抓取滑移会使实际值不同')
    supply.add_argument('--supply',choices=('local','edge','uniform'),help='±8° / ±39° / 全周独立来料（默认）')
    cli.add_argument('--condition',choices=('standard','rough','occluded','uncalibrated'),help='取件观测条件，默认 standard')
    cli.add_argument('--no-guide',action='store_true',default=None,help='取消理线工装，保持线缆载荷')
    cli.add_argument('--sub',type=int,choices=(1,2,4,8),help='旋拧物理积分频率相对 1920 Hz 的倍数')
    args=cli.parse_args()
    if args.offset is not None:
        if not -180. <= args.offset <= 180.:
            cli.error('名义来料偏差需在 ±180° 内')
        args.supply='set'+str(args.offset)
    if args.verify:
        if len(sys.argv)!=(2 if sys.argv[1].startswith('--verify=') else 3):
            cli.error('--verify 只用于读取一份记录，不运行新动作')
        verify(args.verify.resolve())
    else:
        launch(args)
