"""Report the measured intervals separately from the reference observation.
The short controls are diagnostic windows, never extra assembly trials.
"""
from pathlib import Path
import csv,json,hashlib,math
root=Path(__file__).resolve().parents[1]/'验证/导向'
def read(f):return json.loads(f.read_text())
def write(path,items):
    with path.open('w',encoding='utf-8-sig')as fp:
        w=csv.DictWriter(fp,fieldnames=list(items[0]),lineterminator='\n');w.writeheader();w.writerows(items)
def build(root=root):
    folder=root/'第二处'
    rows=[];ranges=[]
    max_pauses=max(len(read(p)['loosen']['events'])for p in (root/'装配台架').glob('*_free_*.json'))
    for hz in (7680,15360,30720):
        for kind in ('A','B','C','TE'):
            val=read(root/'装配台架'/f'{kind}_free_{hz}.json')
            assert val['cycle_ok'] and val['dimensions']==8 and val['hz']==hz and val['model']==kind
            f=val['tighten'];r=val['loosen']
            events=[s for s in r['events']if s['kind']=='行程中']
            assert f['n']==f['in_travel']+f['on_stop'] and len(events)==r['n']
            assert all(x['duration_ms']>=10 for x in events)
            if kind in ('A','B'):
                assert val['max_pairs']==0
            else:assert val['hold_pairs']==128
            track=dict(model=kind,Hz=hz,tighten_in_travel=f['in_travel'],tighten_under_stop=f['on_stop'],
                loosen_in_travel=len(events),hold_min_contact_N=val['hold_min_shoulder_N'],pairs=val['hold_pairs'],
                gap_peak_um=val['interference_um'],record_sha256=val['record_sha'])
            for j in range(max_pauses):
                track['reverse_deg_'+str(j+1)]=events[j]['deg'] if j<len(events)else ''
                track['duration_ms_'+str(j+1)]=events[j]['duration_ms'] if j<len(events)else ''

            ranges.append(track)
        commands=set();mesh=set();states=set()
        for mu in (25,0):
            for x in (100,25):
                key=f'free_{hz}_{mu}_{x}';v=read(folder/(key+'.json'))
                assert v['hz']==hz and not v['axial_fixture']and v['window_deg']==[-5.,5.]
                assert v['mu_pin']==mu/100 and v['x_initial_mm']==x/100 and v['end_deg']>5
                commands.add(v['input_sha']);mesh.add(v['geometry_sha'])
                states.add((mu,x))
                hits=[d for d in v['intervals'] if d['in_window']]
                assert len(hits)==v['window_pauses']
                if mu:assert v['window_min_pairs']==128
                line=dict(Hz=hz,mu=v['mu_pin'],initial_setback_mm=x/100,pauses=len(hits),min_loaded_pairs=v['window_min_pairs'],
                       first_deg=hits[0]['cam_angle_deg']if hits else '',first_ms=hits[0]['duration_ms']if hits else '',
                       additional_deg=hits[1]['cam_angle_deg'] if len(hits)>1 else '',additional_ms=hits[1]['duration_ms']if len(hits)>1 else '',
                       max_drive_Nm=v['window_max_drive_Nm'],report_sha256=hashlib.sha256((folder/(key+'.json')).read_bytes()).hexdigest())
                rows.append(line)
        assert len(commands)==len(mesh)==1 and len(states)==4
    assert len(rows)==len(ranges)==12
    write(folder/'摩擦与位置.csv',rows)
    write(root/'核验/台架逐段.csv',ranges)
    print('full cycles',len(ranges),'local windows',len(rows),'split occurrences',sum(x['pauses']==2 for x in rows))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--version',choices=['导向','平衡'],default='平衡')
    opt=p.parse_args();build(root.parent/opt.version)
