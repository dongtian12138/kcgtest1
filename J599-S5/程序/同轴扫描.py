"""整程步长、起扣、摩擦、轮廓与因果对照。全部为同轴局部台架。"""
from pathlib import Path
import argparse
import json
import math
import numpy as np

from 同轴工具 import DEFAULT, D, S4_INPUT, DEG, put, csv_write
from 整程核验 import record,line
from 单头与空程 import free_turn,free_line
from 历史对照 import run_old

V_REFERENCE = dict(phase=math.radians(35.6923048454133),height=.25,
                   half_width_deg=2.5,crest_half_deg=0.,crown_blend_deg=0.)
BASE_HZ = 128000


def saved_mass(case):
    path = Path(__file__).parent/'同轴历史'/'V形质量.json'
    m = json.loads(path.read_text(encoding='utf-8'))['cad']
    return (m['plug_full' if case=='C' else 'plug']['mass_g'],
            m['ring']['mass_g'],m['ring']['I_com_kg_mm2'][2][2])


def compact(rec):
    item = line(rec)
    for side in ('tighten','loosen'):
        d = rec[side]
        for field in ('travel_deg','delta_D_mm','delta_S_mm','delta_x_mm'):
            item[side+'_'+field] = d[field]
    item['initial_offset_deg'] = rec['start_offset_deg']
    item['phase_deg'] = rec['phase_deg']
    item['front_lobes'] = len(rec['loaded_forward_ramps'])
    item['lift_slow_ms'] = ' / '.join(f'{p["longest_slow_ms"]:.6g}' for p in rec['loaded_reverse_ramps'])
    item['extra_drive_Nm'] = ' / '.join(f'{p["added_drive_Nm"]:.6g}' for p in rec['loaded_reverse_ramps']
                                        if p['added_drive_Nm'] is not None)
    return item


def sweep_set(dest=DEFAULT):
    all_rows = []
    thresholds = []
    for hz in (128000,64000,256000,512000,32000):
        for code,leaf in [('A',.12),('B',.12),('C',.12),('C',.14),('C',.15)]:
            key = '基准' if leaf==.12 else f'夹簧{leaf:.3f}'
            label = code if leaf==.12 else code+f'_{round(1000*leaf)}'
            path = dest/'步长'/f'{label}_{hz}.json'
            saved = dest/f'{code}_同轴' if hz==BASE_HZ and leaf==.12 else None
            a = record(code,hz,key,leaf_t=leaf,trace=saved)
            put(path,a)
            all_rows.append(compact(a))
            for side in ('tighten','loosen'):
                for v in a[side]['threshold_check']:
                    thresholds.append(dict(case=code,leaf_t_mm=leaf,hz=hz,side=side,**v))
        print('步长',hz,flush=True)
    csv_write(dest/'步长/整程.csv',all_rows)
    csv_write(dest/'步长/门限九组.csv',thresholds)
    return all_rows


def hypotheses(code):
    # Changes are independent unless explicitly named together.
    yield '机构','后平面',dict(height=0.)
    yield '机构','前置凸包',dict(front_detent=True)
    yield '机构','三等分',dict(teeth=3)
    yield '机构','单面V同质量',V_REFERENCE
    yield '机构','单面V冻结',dict(**V_REFERENCE,mass_override=saved_mass(code))
    for offset in (-120.,0.,120.):
        yield '起扣',f'入口{offset:+.0f}',dict(offset=offset)
    for degrees in range(0,90,10):
        yield '起扣',f'绝对相位{degrees:02d}',dict(phase=math.radians(degrees))
    for delta in (-10,-5,5,15):
        yield '起扣',f'名义首坡{105+delta}',dict(phase=D.Setup().phase+math.radians(delta))
    for name,levels in [('mu_shield',(.10,.15,.22)),('mu_thread',(.10,.20)),
                        ('mu_bearing',(.08,.16)),('mu_cam',(.12,.22)),('play',(1.,1.08)),
                        ('k_cam',(5000.,20000.)),('rounding_deg',(.03,.1,.2)),
                        ('height',(.20,.30)),('k_shield',(175.,700.))]:
        for value in levels:
            yield '敏感性',f'{name}={value:g}',{name:value}
    for value in (.80,1.50):
        yield '敏感性',f'胶料G={value:g}',dict(G_lip=value,G_ring=value)
    if code=='C':
        for value in (.18,.30):
            yield '敏感性',f'mu_pin={value:g}',dict(mu_pin=value)
    for name,settings in [
            ('原始表截去负向支路',dict(lip_mode='no_tension')),
            ('回程也用加载支路',dict(hysteresis=False)),
            ('同表关闭锥面修正',dict(shield_cone=False)),
            ('S4屏蔽簧与原摩擦',dict(shield_table='shield_s4',mu_shield=.10,shield_cone=False)),
            ('S4屏蔽簧与建议摩擦',dict(shield_table='shield_s4',shield_cone=False)),
            ('只按自由冠位降阶',dict(shield_table='shield_reduced',shield_cone=False)),
            ('同算法冠位10.505',dict(shield_table='shield_10505_107_moving')),
            ('同算法冠位9.80',dict(shield_table='shield_09800_107_moving')),
            ('同算法片厚0.100',dict(shield_table='shield_09450_100_moving')),
            ('同算法片厚0.115',dict(shield_table='shield_09450_115_moving'))]:
        yield '材料',name,settings
    for name,value in [('rate',1.),('rate',2.),('stiffness',2500.),('stiffness',5000.),
                       ('damping',15.),('damping',60.)]:
        yield '外驱',f'{name}={value:g}',{name:value}


def differential(dest=DEFAULT):
    groups = {}
    for code in 'ABC':
        for group,tag,settings in hypotheses(code):
            hz = BASE_HZ if group=='机构' or tag.startswith('入口') else 64000
            match = tag=='单面V冻结'
            save = dest/'历史'/f'{code}_单面V' if match else None
            a = record(code,hz,tag,trace=save,**settings)
            if group!='外驱' and 'offset' not in settings:
                assert a['input_sha256']==S4_INPUT
            put(dest/group/f'{code}_{tag}.json',a)
            groups.setdefault(group,[]).append(compact(a))
        print('对照',code,flush=True)
    for key,rows in groups.items():
        csv_write(dest/key/f'{key}.csv',rows)
    rows = []
    for f in (0.,5.,-3.,-25.):
        for sign in (1,-1):
            for label,params in [('双面',{}),('冻结单面V',dict(**V_REFERENCE,mass_override=saved_mass('A'))),
                                 ('同质量单面V',V_REFERENCE),('入口圆滑0.2度',dict(rounding_deg=.2)),
                                 ('后平面',dict(height=0.))]:
                r = free_turn(f,sign,BASE_HZ,**params)
                rows.append(dict(profile=label,**free_line(r)))
    csv_write(dest/'历史/单插头轮廓对照.csv',rows)
    run_old(dest)
    return groups


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dest',type=Path,default=DEFAULT)
    ap.add_argument('--part',choices=['all','step','compare'],default='all')
    arg = ap.parse_args()
    if arg.part!='compare':
        sweep_set(arg.dest)
    if arg.part!='step':
        differential(arg.dest)
