"""离线核对同轴台架记录。数值一致性与附件预测分开列示。"""
from dataclasses import asdict
from pathlib import Path
import argparse
import csv
import json

import numpy as np
from 同轴工具 import D,DEFAULT,ROOT,S4_INPUT,sha,put,csv_write,check,earlier
from 同轴扫描 import hypotheses


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def inputs():
    code = ROOT/'程序'
    files = [D.data/'mass.json',D.data/'spec.json',D.src/'rig.cpp']
    files += [D.data/'j599'/name for name in ('__init__.py','dynamics.py','ratchet.py','spec.py','gauge.py','helix.py')]
    for stem in ('seal_ring','lip_empty','lip_socket','lip_populated','pin','pin_140','pin_150',
                 'shield','shield_reduced','shield_s4','shield_10505_107_moving','shield_09800_107_moving',
                 'shield_09450_100_moving','shield_09450_115_moving'):
        files.append(D.src/(stem+'.csv'))
    files += [code/(name+'.py') for name in ('同轴工具','单头与空程','整程核验','末段加载','换向与游隙',
                                          '同轴补验','历史对照','载荷补验','同轴扫描','复核同轴','同轴台架')]
    files += [code/'同轴历史'/name for name in ('S3参数.json','S3质量.json','V形质量.json',
                                             'legacy.py','rig.cpp','washer.json','spring.csv')]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def verify(dest=DEFAULT,write=False):
    if not __debug__:
        raise RuntimeError('请勿以 -O 或 -OO 关闭数值核验')
    dest = Path(dest)
    original = inputs()
    _,u = earlier()
    all_npz = sorted(dest.rglob('*.npz'))
    reads = 0
    for path in all_npz:
        with np.load(path,allow_pickle=False) as pack:
            for name in pack.files:
                a = pack[name]
                assert a.size>0
                if a.dtype.names:
                    for f in a.dtype.names:
                        assert np.isfinite(a[f]).all(),(path,name,f)
                elif a.dtype.kind not in ('U','S'):
                    assert np.isfinite(a).all(),(path,name)
                reads += 1
    checks = []
    def note(name,case,signal,reading,consistent,source):
        assert (dest/source).is_file(),source
        checks.append(dict(test=name,case=case,comparison=signal,reading=reading,
            agrees_with_proposal=('未设真值' if consistent is None else '是' if consistent else '否'),
            evidence=source))
    f = '单插头/双向整圈.csv'
    samples = table(dest/f)
    for load,name,threshold,count in [(0,'T2',.01,0),(5,'T3',None,0),(-3,'T3',.04,0),(-25,'T4',None,4)]:
        pair = [s for s in samples if int(s['hz'])==128000 and float(s['force_N'])==load]
        assert sorted(int(x['sign']) for x in pair)==[-1,1]
        for r in pair:
            key = f'A {load:+d} N '+('顺' if int(r['sign'])>0 else '逆')
            note(name,key,'行程近停次数',int(r['dwell_count']),int(r['dwell_count'])==count,f)
            for k,label in [('drive_peak_Nm','驱动峰值 N·m'),('reaction_peak_Nm','止推反矩峰值 N·m')]:
                value = float(r[k])
                note(name,key,label,value,None if threshold is None else value<threshold,f)
            if name=='T4':
                ds = [float(v) for v in r['peak_spacing_deg'].split('/')]
                note(name,key,'峰间距 °',r['peak_spacing_deg'],len(ds)==3 and max(abs(x-90.) for x in ds)<=1.,f)
                asym = float(r['asymmetry_drive_peak_pct'])
                note(name,key,'两向驱动峰差 %',asym,asym<2.,f)
    f = '中段/中段摘要.json'
    for q in read(dest/f):
        if q['case'] not in ('A','B'):
            continue
        if q['command_deg']==60:
            key = q['case']
            note('T5',key,'螺母退量 mm',q['nut_retreat_mm'],1.05<=q['nut_retreat_mm']<=1.25,f)
            note('T5',key,'60°指令结束时 x 达后止推 mm',q['x_end_mm'],q['first_back_deg'] is not None,f)
            note('T5',key,'前59°本体位移绝对峰 mm',q['peak_body_0_59_mm'],q['peak_body_0_59_mm']<.05,f)
            note('T5',key,'前59°含启动的扭矩绝对峰 N·m',q['peak_drive_0_59_Nm'],q['peak_drive_0_59_Nm']<.02,f)
            note('T5',key,'55°–59°段扭矩绝对峰 N·m',q['peak_drive_55_59_Nm'],q['peak_drive_55_59_Nm']<.02,f)
        else:
            note('T5',q['case'],'另一次70°指令中首次后止推角 °',q['first_back_deg'],None,f)

    energy = []
    count = 0
    cycles = []
    failures = []
    def cycle_check(v):
        nonlocal count
        count+=1
        h = v['numerics']
        assert h['substep_positive_normal_error_mJ']<1.e-8
        assert h['substep_positive_shear_error_mJ']<1.e-8
        assert h['sum_abs_balance_error_mJ']<1.e-4
        energy.append(h)
        assert v['hold_moment_Nm']==0.
        assert len(v['loosen']['threshold_check'])==9
        if not v['cycle_ok']:
            failures.append(dict(case=v['case'],tag=v['tag'],hold_N=v['hold_min_shoulder_N'],
                                 final_mm=v['D_final_mm']))
    for code in 'ABC':
        f = f'{code}_同轴.json'
        a = read(dest/f)
        assert a['input_sha256']==S4_INPUT and a['setup']==asdict(D.Setup.for_build(code))
        with np.load(dest/f'{code}_同轴.npz',allow_pickle=False) as pack:
            assert np.array_equal(pack['waveform'],u)
            y = pack['trace'].view(np.recarray)
            assert list(y.dtype.names)==D.columns
            check(y)
            assert max(y.peak_thread)>0.
            assert min(y.min_seat_N[(y.t>4.854+1e-10)&(y.t<=5.084+1e-10)])==a['hold_min_shoulder_N']
            assert max(abs(y.moment_ramp_Nmm+y.moment_ramp_friction_Nmm+
                           y.moment_pad_Nmm-y.moment_back))<1e-8
        amps = a['loaded_reverse_ramps']
        angles = [p['from_deg'] for p in amps]
        close = len(angles)==3 and 100.<=angles[0]<=110. and max(abs(np.diff(angles)-90.))<=2.
        note('T6',code,'抵肩、零矩保持、针数及退出',str(a['cycle_ok']),a['cycle_ok'],f)
        note('T6',code,'旋紧行程近停次数',a['tighten']['n'],a['tighten']['n']==0,f)
        note('T6',code,'三处受载斜坡入口 °',' / '.join(f'{x:.4f}' for x in angles),close,f)
        note('T6',code,'旋松行程近停总数',a['loosen']['n'],a['loosen']['n']==3,f)
        note('T6',code,'其中近停时斜坡有负载',a['loosen']['n_on_ramp'],a['loosen']['n_on_ramp']==3,f)
        note('T6',code,'全部相位几何脱牙角 °（建议约346°，无公差）',a['contact_to_clear_deg'],None,f)
        note('T6',code,'起松驱动峰 N·m',a['start_peak_Nm'],None,f)
        note('T6',code,'孔周密封回程最小轴力 N',a['lip']['min_return_N'],None,f)
        for hz in (32000,64000,128000,256000,512000):
            for marker in (['','_140','_150'] if code=='C' else ['']):
                v = read(dest/'步长'/f'{code}{marker}_{hz}.json')
                assert v['input_sha256']==S4_INPUT
                cycle_check(v)
                cycles.append(v['cycle_ok'])
                if hz==128000 and not marker:
                    assert v==a
        for group,tag,settings in hypotheses(code):
            path = f'{group}/{code}_{tag}.json'
            q = read(dest/path)
            cycle_check(q)
            if group!='外驱' and 'offset' not in settings:
                assert q['input_sha256']==S4_INPUT
            if group=='机构':
                n,m = q['tighten']['n'],q['loosen']['n']
                label = f'{n} / {m}'
                ok = n==m==0 if tag=='后平面' else (n>0 and m==0) if tag=='前置凸包' else None
                note('T7',code,tag+' 的旋紧 / 旋松原始近停',label,ok,path)
        for hz in (64000,128000):
            summary = read(dest/'换向'/f'{code}_{hz}.json')
            steps = summary['stages']
            short = lambda g,s: next(p for p in steps if p['group']==g and p['stage']==s)
            base = short('自由','脉冲')
            assert abs(summary['start']['actual_deg']-200.)<.01
            assert base['initial_sha256']==short('无脉冲','小扭矩')['initial_sha256']
            assert base['initial_sha256']==short('夹紧本体','脉冲')['initial_sha256']
            assert base['seconds']==.030
            h = short('自由','小扭矩')
            m = short('自由','推拉')
            assert h['initial_sha256']==base['final_sha256'] and m['initial_sha256']==h['final_sha256']
            for stage in ('仅撤轴力','全撤'):
                assert short('自由',stage)['initial_sha256']==m['final_sha256']
                assert short('自由',stage)['seconds']==10.
            assert m['seconds']==h['seconds']==10.
            assert len(summary['pull_pairs'])==25
        branches = read(dest/'末段'/f'{code}_分支.json')['branches']
        assert len({x['checkpoint_sha256'] for x in branches})==1 and len(branches)==5
        for b in branches:
            if b['positive_limit_Nm'] is not None:
                assert b['drive_peak_Nm']<=b['positive_limit_Nm']+1e-9
            assert b['hold_input_peak_Nm']==0.
    for q in read(dest/'历史/S3复跑.json'):
        note('T7',q['case'],'历史预紧下中段未用轴隙占比 %',100*q['mid_unspent_fraction'],None,'历史/S3复跑.json')
    assert len(table(dest/'接触核验/角度采样.csv'))==153
    assert len(table(dest/'换向/推拉端点步长.csv'))==80
    assert len(table(dest/'单插头/三版与推拉等级.csv'))==48
    crossing = read(dest/'接触核验/守恒与复放.json')
    assert crossing['geometry']['max_gap_difference_mm']<1.e-10
    assert max(t['abs_storage_closure_error_mJ'] for t in crossing['transitions'])<1e-10
    summary = dict(version=D.config['version'],S4_input_sha256=S4_INPUT,stage_columns=len(D.columns),
                   npz=len(all_npz),arrays=reads,full_cases=count,
                   completed_time_step_cycles=sum(cycles),step_cycles=len(cycles),
                   incomplete_runs=failures,
                   max_errors={key:max(h[key] for h in energy) for key in (
                       'substep_positive_normal_error_mJ','substep_positive_shear_error_mJ',
                       'substep_positive_back_error_mJ','balance_force_N','balance_moment_Nmm',
                       'sum_abs_balance_error_mJ')},
                   observations_compared=len(checks),
                   proposal_differences=[x for x in checks if x['agrees_with_proposal']=='否'])
    if write:
        put(dest/'输入清单.json',original)
        put(dest/'同轴复核.json',summary)
        csv_write(dest/'T2至T7.csv',checks)
    else:
        assert original==read(dest/'输入清单.json'),'同轴计算所用源码或材料表有变化'
        assert summary==read(dest/'同轴复核.json'),'重读汇总与记录不符'
    return summary


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dest',type=Path,default=DEFAULT)
    ap.add_argument('--write',action='store_true',help='按现有记录生成清单和核验表')
    args = ap.parse_args()
    result = verify(args.dest,args.write)
    print('完成数值复核',result['full_cases'],'整程，附件预测差异',len(result['proposal_differences']),'条')
