"""单插头跨版本一致性和推拉冲击步长复算。"""
from pathlib import Path
import argparse
import copy
import numpy as np

from 同轴工具 import DEFAULT,D,csv_write,put,zeros,prepare,cadence
from 单头与空程 import free_turn,free_line
from 换向与游隙 import Campaign,rates,PULSE


def detached(dest=DEFAULT):
    rows = []
    identical = []
    for hz in (64000,128000,256000,512000):
        for f in ((0.,5.,-3.,-20.,-25.,-30.) if hz==128000 else (-20.,-30.)):
            for sign in (1,-1):
                reference = None
                for code in ('ABC' if hz==128000 else 'A'):
                    r = free_turn(f,sign,hz,code=code)
                    vals = np.array([r['drive_peak_Nm'],r['reaction_peak_Nm'],r['median_running_Nm'],
                                     r['min_x_mm'],r['max_x_mm'],r['minimum_abs_speed_rad_s']])
                    if reference is None:
                        reference = vals
                    delta = max(abs(reference-vals))
                    if code!='A':
                        identical.append(delta)
                    extra = [e for e in r['events']['events'] if
                             e['kind']=='行程中' and e['surface']=='后平面']
                    rows.append(dict(**free_line(r),ramp_dwells=r['events']['n_on_ramp'],
                        secondary_dwells=r['events']['non_ramp_n'],
                        longest_secondary_ms=max((e['duration_ms'] for e in extra),default=0.),
                        max_abs_difference_vs_A=delta))
    assert max(identical)<1.e-10
    csv_write(dest/'单插头/三版与推拉等级.csv',rows)


def impulse_check(dest=DEFAULT):
    # Repeat only the prescribed sleeve-load path. The C and B 64/128 kHz
    # runs and the remaining control branches are archived separately.
    rows = []
    cycles = []
    for hz in (64000,128000,256000,512000):
        cfg = D.Setup.for_build('A')
        rig,initial = prepare(cfg,hz,True)
        load = rates(hz)
        small = load['small_Nm']
        test = Campaign(hz,'A')
        start = rig.q.copy()
        pulse = test.section(rig,start,'自由','脉冲',-PULSE,ms=30)
        hold = test.section(pulse,start,'自由','小扭矩',-small)
        fixed = D.Setup.for_build('A',mated=False,clamped_body=True)
        single = D.Rig(fixed,q0=D.initial(fixed,depth=-2.),substeps=cadence(hz))
        single.advance(zeros(250))
        for rise in (0,100):
            label = '缓变' if rise else ''
            test.section(single,single.q,'单插头'+label,'推拉',0.,push_pull=True,damping=0.,rise_ms=rise)
            active = test.section(hold,start,'自由'+label,'推拉',-small,push_pull=True,rise_ms=rise)
            test.section(active,start,'自由'+label,'仅撤轴力',-small,rise_ms=rise,first_force=-35.)
            if not rise:
                test.section(active,start,'自由','全撤',0.,damping=0.)
        rows.extend(test.rows)
        cycles.extend(test.pulls)
        print('载荷步长',hz,flush=True)
    csv_write(dest/'换向/推拉冲击步长.csv',rows)
    csv_write(dest/'换向/推拉端点步长.csv',cycles)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dest',type=Path,default=DEFAULT)
    args = ap.parse_args()
    detached(args.dest)
    impulse_check(args.dest)
