"""Separate the axial handoff, requested withdrawal and measured travel.
Cross-check the original departure ledger off-line, without grading here.
"""
from 进度 import *
def extract(v,t):
    p,m,o=paths(v,t);x=read(o/'整程.json')
    if not x['short_verified']:return
    f=p/'manifest.json'
    dep='finish/trajectory.csv.departure';z=p/dep
    loaded=read(o/'实际装载.json')
    assert sha(f)==loaded['manifest'] and sha(z)==read(f)[dep]
    one,=lines(z)
    assert one['observed']=='CLEAR' and int(one['packets'])==720
    travel=float(one['withdrawal_mm']);observed=float(one['min_motion_mm'])
    assert travel>0 and observed>=travel-.10 and float(one['max_digit_error_rad'])<=.002
    assert abs(float(one['free_residual_N']))<=float(one['band_N'])
    assert abs(float(one['free_residual_Nm']))<=float(one['band_Nm'])
    assert x['record']==sha(p/'result.json') and x['handoff']==read(p/'result.json')['handoff_mm']
    write(o/'撤手观测.json',dict(reader=sha(Path(__file__)),official=sha(o/'整程.json'),record=sha(z),
        manifest=sha(f),observation=one,command_mm=travel,minimum_mm=observed,handoff_mm=x['handoff']))
    print(v,t,x['handoff'],travel,observed)
if __name__=='__main__':assert __debug__;extract(*sys.argv[1:])
