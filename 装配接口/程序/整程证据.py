"""Postprocess only. Do not change any controller result, score or sensor input.
Accept a finished trial with a verified meter sidecar and the exact model copy.
"""
from pathlib import Path
import argparse,csv,json,sys,os,re
import numpy as np
from 物理回读 import home,sha,read,Model
def check(build,run,log,out):
    r=read(run/'result.json');meta=read(build/'model_provenance.json')
    clearance=read(run/'clearance.json')
    assert meta['control_unchanged']
    mark=Model.from_build(meta);s=mark.S
    assert mark.npairs==meta['metal_pairs']
    for k,v in meta['diff'].items():
        fn=build/k
        if v['output']:assert sha(fn)==v['output'],fn
    meter=run.with_name(run.name+'-meter');u=read(meter/'summary.json')
    assert u['evidence_sha']==sha(run/'result.json')
    assert u['measured_steps']==r['steps']
    source=log.read_text(errors='replace')
    assert u['outcome']==r['outcome'] and r['outcome'] in source
    hold=r['hold'];finished=u['stages']['finish']
    assert hold['hand_contact_steps']==finished['release_finger_contact_steps']
    peaks=np.array(u['maxima_N'])
    from_start=[]
    idx=list(u['stages'])
    for i,stage in enumerate(idx):
        data=u['stages'][stage];f=meter/f'{i}.f64'
        assert sha(f)==data['file_sha256']
        arr=np.memmap(f,dtype='<f8',mode='r').reshape(-1,22)
        z=arr[:,4:].reshape(-1,3,6)
        assert len(z)==data['steps']
        assert np.allclose(z[:,:,0].max(0),data['per_finger_normal_peaks_N'])
        from_start.append(data['detail']['resultant_N']['max'])
    jf=run/'finish/trajectory.csv'
    with jf.open()as stream:fields=stream.readline().strip().split(',')
    names=['t','index','item_z','nut_z','nut_tx','nut_ty','thread_normal','stop_normal','clip_positions','play','spin']
    x=np.loadtxt(jf,delimiter=',',usecols=[fields.index(k)for k in names],skiprows=1,ndmin=2)
    v=dict(zip(names,x.T))
    c=np.abs(np.cos(v['nut_tx'])*np.cos(v['nut_ty']))
    tilt=np.sqrt(np.maximum(0.,1.-c*c))
    # Ry(pi) local frame. The nut origin was shifted by half the available play.
    # The last term is a bound over the tilted rim. This is projected axial
    # overlap of two ideal marks, not a simulated pixel classifier.
    cover=-v['nut_z']-(mark.half+s['ring_front'])*c-s['band_red'][-1]-s['ring_out']*tilt
    z=v['t']>v['t'][-1]-hold['duration_s']
    first=np.where(cover>=0.)[0];i=first[0]if len(first)else None
    failed=[k for k,ok in r['checks'].items()if not ok]
    flags=len(re.findall(r'WARNING:|Warning:|not convex|nan, inf',source,re.I))
    note=build/'MUJOCO_LOG.TXT'
    if note.is_file():flags=max(flags,note.read_text(errors='replace').lower().count('warning'))
    row=dict(key=run.name,model=mark.variant,metal_pair_count=mark.npairs,geometry=meta['version'],id=r['id'],scene=r['scene'],
      gravity=r['gravity_m_s2'],G_ring=meta['law']['material']['G_ring'],G_lip=meta['law']['material']['G_lip'],
      solver_hz=finished['Hz'],total_steps=r['steps'],simulated_s=r['simulated_s'],
      checkpoint_mm=r['at_switch_mm'],handoff_mm=r['handoff_mm'],trigger=r['handoff_reason'],
      strokes=r['n_turns'],net_deg=r['net_nut_deg'],held_min_pairs=hold['pin_sites_in_loaded_groups_min'],
      end_mm=r['final_depth_mm'],end_to_nominal_metal_mm=s['shoulder']-r['final_depth_mm'],
      red_first_body_mm=float(-v['item_z'][i])if i is not None else None,
      hold_min_axial_band_cover_mm=float(cover[z].min()),hold_min_shoulder_N=hold['stop_normal_sum_N'][0],
      hold_min_thread_N=hold['thread_normal_sum_N'][0],hold_s=hold['duration_s'],held_hand_steps=hold['hand_contact_steps'],
      withdrawn=bool(r['checks']['opened_and_withdrawn']),minimum_hand_fixture_mm=clearance['min_gap_mm'],minimum_cable_reserve_mm=clearance['cable_reserve_mm'],
      peak_normal_1_N=peaks[0],peak_normal_2_N=peaks[1],peak_normal_3_N=peaks[2],
      peak_resultant_1_N=np.max(from_start,axis=0)[0],peak_resultant_2_N=np.max(from_start,axis=0)[1],
      peak_resultant_3_N=np.max(from_start,axis=0)[2],
      peak_total_normal_N=max(a['sum_normal_peak_N']for a in u['stages'].values()),
      max_clip_sum_loss_N=r['motion'].get('max_equivalent_load_loss_N'),warnings=flags,
      table_outside=sum(u['extrapolated'].values()),status=r['outcome'],failed='|'.join(failed))
    row={k:v.item()if isinstance(v,np.generic)else v for k,v in row.items()}
    summary=dict(summary=row,scope=meta['result_scope'],controller_same=meta['control_unchanged'],
       law=meta['law'],hold=hold,checks=r['checks'],motion=r['motion'],cable_peak_deg=r.get('cable_peak_deg'),
       receipt={k:sha(run/k)for k in ['input.json','result.json','clearance.json','finish/trajectory.csv','finish/trajectory.csv.poses']},
       load_record=u,geometry=meta['guide_and_flange'],state_archived_as=run.name)
    name=run.name
    path=out/name
    path.mkdir(parents=True,exist_ok=True)
    (path/'证据.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    with (path/'三指与装配.csv').open('w',encoding='utf-8-sig')as fp:
        w=csv.DictWriter(fp,fieldnames=list(row.keys()),lineterminator='\n');w.writeheader();w.writerow(row)
    print(name,r['outcome'],row['failed'],'gap mm',round(row['end_to_nominal_metal_mm'],6),'minimum shoulder',round(row['hold_min_shoulder_N'],4),
          'red',round(row['hold_min_axial_band_cover_mm'],4),'peak',peaks.round(3),'warn',flags,'range',u['extrapolated'],flush=True)
    return row
def combine(folder):
    rows=[read(n)['summary']for n in sorted(folder.glob('*/证据.json')) if 'hold' in read(n)]
    if not rows:return
    with (folder/'汇总.csv').open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('build',type=Path);p.add_argument('run',type=Path);p.add_argument('log',type=Path)
    p.add_argument('--out',type=Path,default=home/'验证/地面')
    a=p.parse_args();check(a.build,a.run,a.log,a.out);combine(a.out)
