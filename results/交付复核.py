"""从已解开压缩包的 test 目录复核。使用 python 交付复核.py test 新目录。
04、19、20、21、22 组足以复核开发对照，23 组为交付版。只读离线记录。
"""
import argparse, csv, json, hashlib, math
from pathlib import Path
import numpy as np
import pandas as pd
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('test',type=Path)
parser.add_argument('out',type=Path)
args=parser.parse_args()
y=args.test
dest=args.out
dest.mkdir(exist_ok=True,parents=True)
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def table(name,rows):
    if not rows:return
    df=pd.DataFrame(rows)
    df.to_csv(dest/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.12g',lineterminator='\n')
    print(name,len(rows))
def prefix(a,b):
    n=min(len(a),len(b))
    for j in range(0,n,20000):
        k=slice(j,min(n,j+20000))
        changed=np.flatnonzero((a[k].view('uint64')!=b[k].view('uint64')).any(axis=1))
        if len(changed):return int(changed[0]+j)
    return n

def goal(q):
    r=read(q/'result.json')
    h=r.get('hold',{})
    e=read(q/'start/start.json')['log']
    p=q/'finish/trajectory.csv.forces'
    rot=pd.read_csv(p) if p.is_file() else None
    flags=r.get('checks',{})
    return dict(initial=e['initial_yaw'],cue=e.get('fall_at'),attempt=e.get('declared'),crossed=e.get('clear_85_t',-1)>=0,
         seek=e['reason'],outcome=r['outcome'],fault='+'.join(k for k in flags if not flags[k]),
         handoff_mm=r.get('handoff_mm'),turns=r.get('n_turns'),nut_deg=r.get('net_nut_deg'),
         end_mm=rot.depth1.iloc[-1] if rot is not None else e['end_depth'],
         seat=bool(rot.max_stop.max()>0) if rot is not None else False,
         seat_min=(h.get('stop_normal_sum_N') or [None])[0],thread_min=(h.get('thread_normal_sum_N') or [None])[0],
         pins=h.get('pin_sites_in_loaded_groups_min'),hand=h.get('hand_contact_steps'),
         finger_space=r.get('geometry',{}).get('min_gap_mm'),wire_space=r.get('geometry',{}).get('cable_reserve_mm'),
         model_twist_deg=r.get('cable_peak_deg'),commands=r.get('commanded_turns_deg'),
         lost_steps=r.get('motion',{}).get('no_ring_during_rotation_steps'),
         one_or_less_steps=r.get('motion',{}).get('only_one_or_fewer_steps'))

def cycle():
    runs=[]
    for i in range(2032,2044):
        for label in ('local','edge'):
            name=f'{i}_{label}'
            src,dst=[y/k/name for k in ['cohort26','cycle90']]
            same={t:sha(src/'pickup'/t)==sha(dst/'pickup'/t) for t in
                  ('coordinates.npz','depth.npz','faces.json','parameters.json','state.npz')}
            assert all(same.values())
            a,b=goal(src),goal(dst)
            gain=int(b['outcome']=='SEATED_AND_LOADED')-int(a['outcome']=='SEATED_AND_LOADED')
            runs.append(dict(name=name,paired_pickup=True,old=a['outcome'],old_seek=a['seek'],gain=gain,**b))
    table('同取件起点的装配',runs)
def entry():
    rows=[]
    for p in sorted((y/'held94').glob('*/comparison.json')):
        d=read(p)
        m=y/d['original']
        assert sha(m/'pickup/index.json')==d['pickup']
        a,b=[np.load(z/'start/packets.npz') for z in (m,p.parent)]
        assert np.array_equal(a['config'],b['config'])
        for field,col in [('actions','actions'),('observations','samples')]:
            assert prefix(a[col],b[col])==d[field]
        destlog=read(p.parent/'start/start.json')['log']
        d.update(crossed_after=destlog['clear_85_t']>=0,after_trial=destlog['declared'])
        rows.append(d)
    table('同持件起点的制动',rows)
    rows=[]
    for p in sorted((y/'guards93').glob('*/intervention.json')):
        d=read(p)
        assert sha(y/d['source']/'start/packets.npz')==d['ref']
        assert sha(p.parent/'start/packets.npz')==d['file']
        if d['fault']=='none':
            assert d['prefix_obs']==d['prefix_actions']==d['samples']
        else:
            assert d['bar_outside']==0 and d['bar_contacts']>0
        rows.append(d)
    table('实体堵槽核验',rows)
    rows=[]
    for p in sorted((y/'ear100').glob('*/result.json')):
        ref=y/'held94'/p.parent.name/'start'
        new=p.parent/'start'
        a,b=[np.load(z/'packets.npz')for z in (ref,new)]
        old,cur=[read(z/'start.json') for z in (ref,new)]
        assert old['prefix']==cur['prefix']
        x1,x2=[k['options']['tuning'] for k in (old,cur)]
        assert [k for k in x1 if x1[k]!=x2[k]]==['run_force']
        rows.append(dict(name=p.parent.name,old=old['log']['reason'],new=cur['log']['reason'],
            original=x1['run_force'],empirical=x2['run_force'],first_action=prefix(a['actions'],b['actions']),
            first_sample=prefix(a['samples'],b['samples']),t1=len(a['samples']),t2=len(b['samples']),
            same_pose=sha(ref/'poses.npy')==sha(new/'poses.npy')))
    table('低载分类自动估计',rows)

def hard():
    rows=[]
    for name,groups in [('2042_local',['cycle90','reverse101']),('2042_edge',['cycle90','reset97','inset102']),
            ('2043_local',['cycle90','echo96','abut98'])]:
        orig=y/'cycle90'/name
        for g in groups:
            p=y/g/name
            assert sha(orig/'start/carry.npz')==sha(p/'start/carry.npz')
            w=goal(p)
            for ext,width in [('ticks',29),('poses',25)]:
                src,actual=[np.memmap(d/'finish'/('trajectory.csv.'+ext),dtype='<f8',mode='r').reshape(-1,width) for d in (orig,p)]
                w[ext+'_identical_prefix']=prefix(src,actual)
                if ext=='ticks':t=actual
            stages=pd.read_csv(p/'finish/trajectory.csv.forces')
            phases=pd.read_csv(p/'finish/phases.csv')
            for b in stages.query('act==6').itertuples():
                mark=int(b.index)
                lo,hi=np.searchsorted(t[:,0],[mark,mark+1])
                z=t[lo:hi]
                q=phases.iloc[mark]
                rows.append(dict(group=g,name=name,stage=mark,why=int(q.stop),roll_command=q.turn_cmd,
                  wrist_deg=math.degrees(z[0,7]-z[-1,7]),wrist_advance=z[0,4]-z[-1,4],
                  initial_load=z[0,16],peak_load=z[:,16].max(),nut_motion=math.degrees(b.spin1-b.spin0),
                  item_end=b.depth1,stop_peak=b.max_stop,**w))
    table('旋紧反例逐段复核',rows)
def main():
    rows=[]
    for p in sorted((y/'pilot103').glob('*/manifest.json')):
        d=p.parent
        r=read(d/'result.json')
        row=goal(d)
        for k,v in read(p).items():assert sha(d/k)==v,k
        rows.append(dict(name=d.name,**row,**r.get('release_trace',{})))
        if d.name=='1864_uniform':
            z=np.load(d/'start/tap.npz')
            x=pd.DataFrame(z['values'],columns=z['columns'])
            x['seconds']=r['pickup_s']+x.step/1920.
            x['physical_yaw_deg']=np.degrees(x.pose_c)
            x['physical_depth_mm']=-x.pose_z
            x['encoder_inward_mm']=-x.encoder_z
            x['command_deg_s']=np.degrees(x.speed)
            marks=r['seek_clock_s']
            print('first cue, controlled trial, axial proof',marks['fall'],marks['confirm_turn_end'],marks['three_bins'])
            x['local_s']=x.step/1920.
            window=((x.local_s-marks['fall']).abs()<=.38) | ((x.local_s-marks['confirm_turn_end']).between(-.55,1.))
            x=x.loc[window,['seconds','stage','packet_z','mean_z','encoder_inward_mm','bins','command_deg_s',
                   'physical_yaw_deg','physical_depth_mm']]
            x.to_csv(dest/'首次降力与真入口.csv',index=False,encoding='utf-8-sig',float_format='%.12g',lineterminator='\n')
    table('交付版逐件结果',rows)

if (y/'cycle90').exists():cycle()
if (y/'held94').exists():entry()
if (y/'reverse101').exists():hard()
if (y/'pilot103').exists():main()
