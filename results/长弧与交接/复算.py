"""Extract evidence from the original physical trials. Timestamps relative to approach.
Example: python end_numbers.py test new-folder"""
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd
root,dest=map(Path,sys.argv[1:3]);dest.mkdir(exist_ok=True,parents=True)
def get(file):return json.loads(file.read_text())
def pack(file):
    with np.load(file/'start/tap.npz')as f:
        return pd.DataFrame(f['values'],columns=f['columns'])
def digest(file):
    with file.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,data):pd.DataFrame(data).to_csv(dest/(name+'.csv'),encoding='utf-8-sig',index=False)
def prefix(p,q):
    with np.load(p/'start/packets.npz')as a,np.load(q/'start/packets.npz')as b:
        x=a['samples'];y=b['samples']
        u=a['actions'];v=b['actions']
    matches=np.where(np.any(u.view('uint64')!=v[:len(u)].view('uint64'),axis=1))[0]
    assert np.array_equal(x,y[:len(x)]) and matches.min()==len(x)-1
    return len(x)
rows=[];captures=[];support=[]
for variant in ['preset','boost']:
    k='1867_uniform_'+variant
    before=root/'retain77'/k
    after=root/'dwell80'/k
    j=prefix(before,after)
    t=pack(after)
    i=t.iloc[j-1:]
    w=i[i.stage==6].iloc[0]
    for b in [before,after]:
        m=get(b/'start/start.json')['log']
        row=dict(case=k,batch=b.parent.name,reason=m['reason'],common_inputs=j,
                 begin_trial_s=t.step[j-1]/1920,verify_s=w.step/1920 if b==after else None,
                 start_approach_deg=m['initial_yaw'],lowest_turn_deg=m['angle_min'],highest_turn_deg=m['angle_max'],
                 scanned_bins=int(m['swept_bins']),contacts=int(m['pressed_bins']),
                 applied_degrees=m['twist_degrees'],result=get(b/'result.json')['outcome'])
        rows.append(row)
    for _,r in t.iloc[j-1-240:j+720].iterrows():
        captures.append(dict(case=k,s=r.step/1920,stage=int(r.stage),since_stop_s=(r.step-t.step[j-1])/1920,
            tip_packet_N=r.packet_z,mean_minus_tare_N=r.mean_z,wrist_before_source_N=r.wrist_z,
            target_turn_deg=np.rad2deg(r.cmd_c),measured_turn_deg=np.rad2deg(r.encoder_c),
            enc_z_mm=r.encoder_z,bins=int(r.bins),command_z_mm=r.cmd_z,
            truth_turn_error_deg=np.rad2deg(r.pose_c),truth_depth_mm=-r.pose_z,
            truth_five_keys_normal_N=sum(r['key'+str(h)] for h in range(5))))
    for p in [after]+([root/'hold87'/k] if variant=='boost' else []):
        f=p/'finish'
        if variant=='boost':assert digest(p/'start/carry.npz')==digest(after/'start/carry.npz')
        z=pd.read_csv(f/'trajectory.csv',nrows=1700)
        x=pd.read_csv(f/'trajectory.csv.forces')
        a=z.loc[z['index']==1];b=z.loc[z['index']==3]
        w=a.iloc[-1];u=x[x['index']==1].iloc[-1];v=x[x.act==6].iloc[0]
        result=get(p/'result.json')
        support.append(dict(case=k,batch=p.parent.name,encoder_delta_mm=a.enc_z.iloc[0]-w.enc_z,filtered_force_N=w.filter_z,
            depth_mm=-w.item_z,tilt_deg=np.rad2deg(np.hypot(w.item_tx,w.item_ty)),
            max_thread_contact_N=u.max_thread,max_guide_contact_N=u.max_guide,
            opening_drop_mm=b.item_z.iloc[0]-b.item_z.iloc[-1],first_net_deg=np.rad2deg(v.spin1-v.spin0),
            turns=sum(x.act==6),hand_contact_hold_steps=x.iloc[-1].hand_contact_steps if x.iloc[-1]['index']==-1 else None,
            stop_min_N=result.get('hold',{}).get('stop_normal_sum_N',[None])[0],
            thread_min_N=result.get('hold',{}).get('thread_normal_sum_N',[None])[0],result=result['outcome']))
save('边端对照',rows);save('停转前后报文',captures);save('三次交接',support)
neg=[]
for s in sorted((root/'end82').glob('*/intervention.json')):
    r=get(s)
    assert r['file']==digest(s.parent/'start/packets.npz') and r['ref']==digest(root/r['source']/'start/packets.npz')
    neg.append(r)
assert len(neg)==3
save('同起点堵槽',neg)
