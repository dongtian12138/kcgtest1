"""Compare every integration step with a 2 kHz readout over the entire drive grid.
Only the input changes sign. Long dwells are event counts, not a subjective scale.
"""
from 逐步手感 import out,experiment_side,csvfile
from itertools import product
import json,csv,numpy as np
def classify(rows):
    info={}
    for side in ('A','C'):
        sub=[v for v in rows if v['version']==side]
        info[side]={}
        for f in ['2','5','10']:
            x=np.array([[r['slow_fraction_'+f],r['over_10ms_'+f],r['min_speed_rad_s'],r['net_periods']]for r in sub]).reshape(-1,2,4)
            assert len(x)==36
            a,b=x[:,0],x[:,1];gap=b[:,0]-a[:,0]
            info[side][f]=dict(pairs=len(x),loosen_longer=int(sum(gap>0)),min_delta_time_frac=float(gap.min()),
               med_time_frac=np.median(x[:,:,0],axis=0).tolist(),
               strictly_forward_and_loosen_dwell=int(sum((a[:,2]>0)&(b[:,1]>0))),
               no_tight_dwell_and_loosen_dwell=int(sum((a[:,1]==0)&(b[:,1]>0))),
               any_both=int(sum((a[:,1]>0)&(b[:,1]>0))),
               no_dwell_either=int(sum((a[:,1]==0)&(b[:,1]==0))),
               tighten_dwell_only=int(sum((a[:,1]>0)&(b[:,1]==0))),
               minimum_net_sleeve_pitches=x[:,:,3].min(axis=0).tolist())
        print(side,info[side]['5'])
    return info
def main():
    rows=[]
    for build,k,w,c in product(('A','C'),(1200.,3500.,7000.),(.4,.8,1.55,2.4),(5.,10.,30.)):
        for sign in (+1,-1):rows.append(experiment_side(sign,128000,c,w,k,version=build))
    csvfile(out/'全步网格.csv',rows)
    info=classify(rows)
    d={k:[]for k in ('A','C')}
    baseline=list(csv.DictReader((out/'中段速度.csv').open(encoding='utf-8-sig')))
    for v,old in zip(rows,baseline,strict=True):
        assert old['case']==v['version']and old['direction']==v['side']
        assert all(float(old[a])==v[b]for a,b in [('command_rad_s','rate_rad_s'),('drive_k_Nmm_rad','k_Nmm_per_rad'),('brake_Nmms_rad','damping_Nmm_s_per_rad')])
        d[old['case']].append([v['slow_fraction_5']-float(old['slow_fraction_5']),v['over_10ms_5']-int(old['stops_10ms_5'])])
    for side in d:
        a=np.asarray(d[side])
        info[side]['paired_readout_2kHz']=dict(max_abs_dwell_fraction_err=float(abs(a[:,0]).max()),different_event_counts=int(sum(a[:,1]!=0)))
    (out/'全步统计.json').write_text(json.dumps(dict(dt_s=1/128000,minimum_dwell_s=.010,fractions_percent=[2,5,10],stats=info),indent=2))
if __name__=='__main__':main()
