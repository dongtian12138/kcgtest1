"""Join successful and stopped runs by their original scenario. No replacement score."""
from pathlib import Path
import json,csv,collections,sys
original=Path(__file__).resolve().parents[1]/'验证/八例'
def read(f):return json.loads(f.read_text())
def table(f,rows):
    with f.open('w',encoding='utf-8-sig')as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def report(version='导向'):
    folder=original if version=='首轮' else original.parent/version/'八例'
    # The intermediate valley experiment changed only the J599 mechanism.
    roots=dict(C=folder,TE=original if version=='双面'else folder)
    if version=='三次':
        roots['TE']=original.parent/'逐牙'/'八例'  # identical unsmoothed thread method in these two batches
    old=read(folder/'C/原始输入核查.json')
    assert old==read(roots['TE']/'TE/原始输入核查.json')
    assert len(old)==len({a['case'] for a in old})==8 and all(a['sub']==4 and a['unchanged_controller_files']>=15 for a in old)
    keys=[a['case']for a in old]
    groups={x:[]for x in ['C','TE']};allrows=[];per=[];events=[]
    for a in old:
        name=a['case']
        row={k:a[k]for k in ('case','profile','M2_end_status','M2_end_mm','M2_min_stop_N')}
        for v in groups:
            d=read(roots[v]/v/name/'原判.json')
            assert d['case']==name and d['model']==v and d['raw_steps']>0
            assert d['outcome'] and d['extrapolation']>=0
            if d['outcome'].startswith('STOP_'):
                assert d['hold_min_stop_N'] is None and d['withdrawn']is None
                stopped=read(roots[v]/v/name/'终止.json')
                assert stopped['result']['outcome']==d['outcome']
                assert stopped['load']['evidence_sha']==d['file_sha256']
                assert stopped['load']['measured_steps']==d['raw_steps']
                stages=stopped['load']['stages']
                assert set(stages)<=set(['transfer','entry','finish']) and stages
                if d['outcome']=='STOP_KEY':assert set(stages)=={'transfer','entry'}
                assert all(t['Hz']==(7680 if k=='finish' else 1920)for k,t in stages.items())
            else:
                data=read(roots[v]/v/name/d['key']/'证据.json')
                assert d['file_sha256']==data['receipt']['result.json']
                assert data['controller_same']and data['load_record']['measured_steps']==d['raw_steps']
                assert data['summary']['status']==d['outcome']
                stages=data['load_record']['stages']
                assert {k:t['Hz']for k,t in stages.items()}==dict(transfer=1920,entry=1920,finish=7680)
                assert sum(t['steps']for t in stages.values())==d['raw_steps']
                peak=read(roots[v].parent/'极值面'/(d['key']+'.json'))
                tick=next(o for o in peak['rows']if o['index']==0)
                i=peak['peak_finger_engine']
                assert tick['normal_N']==max(d[f'normal_{j}_N']for j in (1,2,3))==d[f'normal_{i}_N']
                assert tick['resultant_N']<=d[f'resultant_{i}_N']+1.e-8
                assert abs(tick['end_time_s']-stages['finish']['times_s'][i-1])<1.e-7
                geom=[u for p in tick['pairs']for u in p['collision']]
                assert geom and all(p['gap_bound_mm']<=1.e-7 for p in tick['pairs'] if p['collision'])
                events.append(dict(case=name,model=v,key=d['key'],simulated_s=tick['end_time_s'],F=i,
                    normal_N=tick['normal_N'],simultaneous_resultant_N=tick['resultant_N'],
                    torque_Nmm=tick['torque_Nmm'],contact_points=len(geom),
                    max_abs_tangential=max(abs(p['tangential'])for p in geom),
                    max_radial=max(p['radial']for p in geom),max_to_surface_mm=max(p['distance_to_CAD_mm']for p in geom)))
            groups[v].append(d)
            n=[d[f'normal_{i}_N']for i in range(1,4)];b=[d[f'resultant_{i}_N']for i in range(1,4)]
            row.update({v+'_'+k:d[k]for k in ('outcome','reason','depth_mm','gap_mm','handoff_mm','net_deg','hold_min_stop_N','hold_loaded_pairs','withdrawn','covered_projection_mm','raw_steps','warnings','extrapolation')})
            row[v+'_max_normal_N']=max(n);row[v+'_max_resultant_N']=max(b)
            per.append(dict(case=name,variant=v,outcome=d['outcome'],**{f'F{j+1}_normal_N':f for j,f in enumerate(n)},**{f'F{j+1}_resultant_N':f for j,f in enumerate(b)}))
        allrows.append(row)
    summary=dict(case_count=len(keys),entry_Hz=1920,finish_Hz=7680,M2_original=dict(collections.Counter(a['M2_end_status']for a in old)))
    for v,rows in groups.items():
        complete=[r for r in rows if r['hold_min_stop_N'] is not None]
        def span(label):
            vals=[r[label]for r in complete if r[label]is not None]
            return [min(vals),max(vals)]if vals else None
        summary[v]=dict(original_outcomes=dict(collections.Counter(r['outcome']for r in rows)),
                     all_steps=sum(r['raw_steps']for r in rows),solver_warning_mentions=sum(r['warnings']for r in rows),
                     out_of_table=sum(r['extrapolation']for r in rows),held_records=len(complete),
                     withdrawn=sum(bool(r['withdrawn'])for r in complete),activated=sum(r['hold_loaded_pairs']==128 for r in complete),
                     gap_range_mm=span('gap_mm'),covered_range_mm=span('covered_projection_mm'),handoff_range_mm=span('handoff_mm'),
                     reasons=dict(collections.Counter(r['reason']for r in rows)),
                     peak_normal_N=max(d[v+'_max_normal_N']for d in allrows),peak_resultant_N=max(d[v+'_max_resultant_N']for d in allrows))
        if folder==roots[v]or version=='三次':table(roots[v]/v/'原判.csv',rows)
    table(folder/'峰值接触.csv',events)
    table(folder/'新旧对照.csv',allrows);table(folder/'三指原始峰值.csv',per)
    (folder/'汇总.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--version',choices=('首轮','双面','静摩擦','三次','跨界','压力','分离','导向'),default='导向')
    ns=p.parse_args();report(ns.version)
