"""Match each earlier episode to a separately acquired continuous run.
Overlapping rows are tested independently, never concatenated to obtain
a full trial. Compare the same incoming part and raw physical parameters.
"""
from pathlib import Path
import sys,numpy as np,hashlib,json,csv,math
from 整段复核 import table,sha,read,digest,window
here=Path(__file__).resolve().parent
def section(p):
    stages=table(p);intervals={};n=0
    for r in stages:
        index=int(r['index'])
        if index<0:continue
        width=int(r['steps']);intervals[index]=(n,n+width,r);n+=width
    return intervals,n
def paired(fresh,episode):
    trial=fresh/'finish';meter=fresh.with_name(fresh.name+'-meter')
    start=read(episode/'receipt.json')['station']
    stages,n=section(trial/'trajectory.csv.forces')
    part,count=section(episode/'trace.csv.forces');i0=stages[start][0]
    assert read(episode/'receipt.json')['case']==fresh.name and not read(episode/'receipt.json')['scored']
    verify=['trace.csv.poses','trace.csv.mesh','trace.csv.sensing','trace.csv.guard','thread.f64','bearing.f64','pressure.f64','2.f64']
    assert min(part.keys())==start and i0+count<=n
    packet={}
    for k,col in zip(verify,[31,4,14,78,18,9,12,22]):
        p=episode/k
        q=trial/k.replace('trace.csv','trajectory.csv')if k.startswith('trace.csv')else trial/'m2_steps.f64' if k=='thread.f64' else meter/k
        rate=32 if col in (14,78)else 1
        offset=i0//rate;rows=(i0+count)//rate-offset
        if k=='bearing.f64':offset+=q.stat().st_size//(8*col)-n
        assert p.stat().st_size==rows*8*col and offset>=0,(k,rows,offset)
        u=sha(p);v=digest(q,offset,rows,col)
        packet[k]=dict(continuous=v,episode=u,same=u==v,offset=offset,columns=col,records=rows)
    c=trial/f'trajectory.csv.at_{start}';state=episode/f'trace.csv.at_{start}'
    assert sha(c)==sha(state)
    return dict(entry=start,snapshot=sha(c),steps=count,start_step=i0,all_equal=all(t['same']for t in packet.values()),
           episode_receipt=sha(episode/'receipt.json'),streams=packet)
def read_grasps(r):
    steps,n=section(r/'finish/trajectory.csv.forces')
    meter=r.with_name(r.name+'-meter');q=read(meter/'summary.json')
    assert q['evidence_sha']==sha(r/'result.json')
    assert q['stages']['finish']['file_sha256']==sha(meter/'2.f64')
    data=np.memmap(meter/'2.f64','<f8','r').reshape(-1,22)
    n0=sum(q['stages'][k]['steps']for k in ['transfer','entry'])
    v=np.memmap(r/'digits.f32','<f4','r').reshape(-1,24)[n0:]
    assert len(data)==len(v)==n
    plate=np.fromfile(r/'digits.f32.fixture','<f8').reshape(-1,18)
    out=[]
    cmd={int(p['index']):p for p in table(r/'finish/trajectory.csv.policy')if p['record']=='turn'}
    for i,(a,b,u) in steps.items():
        if int(u['act'])!=6:continue
        c=steps.get(i+5,steps[i])[1];gap=c-a
        x=v[a:c,15:].astype(float).reshape(-1,3,3)[:,::-1]
        contact=plate[(plate[:,0]>=a+n0)&(plate[:,0]<c+n0)&(plate[:,4]>0)]
        force=np.linalg.norm(x,axis=2)
        assert np.max(abs(force-data[a:c][:,[19,13,7]]))<2.e-5
        if len(contact):
            np.add.at(x,(contact[:,0].astype(int)-a-n0,2-contact[:,3].astype(int)),contact[:,15:])
            force=np.linalg.norm(x,axis=2)
        current=data[a:b];count=(current[:,[17,11,5]]>0).sum(1)
        z=steps.get(i-10,steps[i])[2];last=steps.get(i+5,steps[i])[2]
        span=np.ptp(data[a:c,0]);f=force.max(1)
        out.append(dict(action=i,steps=gap,elapsed_s=span+1/7680.,turn_only_steps=b-a,peak_N=force.max(0).tolist(),
           hold_1ms=window(force,1),hold_10ms=window(force,10),hold_100ms=window(force,100),over30_ms=float((f>30.).sum()*1000./7680.),
           over30_impulse_Ns=float(np.maximum(f-30.,0.).sum()/7680.),unloaded_steps=int((count==0).sum()),all_three=int((count==3).sum()),
           flange_rows=len(contact),turn_angular_deg=math.degrees(float(u['spin1'])-float(u['spin0'])),
           measured_wrist_deg=float(cmd[i]['wrist_deg'])if i in cmd else None,command_deg=float(cmd[i]['command_deg'])if i in cmd else None,
           open_depth_mm=float(last['depth1']),feed_mm=float(last['depth1'])-float(z['depth1']) if i-10 in steps else None,
           stop_open_N=float(last['min_stop'])))
    return out
def record_if_ready(r,out):
    """Existing raw binary streams are either on line or verified in XZ."""
    out.mkdir(exist_ok=True,parents=True)
    target=out/(r.name+'.json')
    if (r/'digits.f32').is_file():
        entries=read_grasps(r)
        obj=dict(source=sha(r/'manifest.json'),measurement=sha(r.with_name(r.name+'-meter')/'summary.json'),
                 driver=sha(Path(__file__)),rows=entries)
        if target.exists():assert read(target)==obj
        else:target.write_text(json.dumps(obj,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    else:
        obj=read(target)
        assert obj['source']==sha(r/'manifest.json')and obj['measurement']==sha(r.with_name(r.name+'-meter')/'summary.json')
        assert obj['driver']==sha(Path(__file__))
        entries=obj['rows']
    return entries
def compare(root,v,tag):
    first=root/'终检版';second=root/'提前整程'
    a,b=[x/'整程'/tag for x in (first,second)]
    records=[v/'地面/整程'/(tag+'.json'),v/'提前验证/地面/整程'/(tag+'.json')]
    old,new=map(read,records)
    for x,r in [(a,old),(b,new)]:
        assert sha(x/'result.json')==r['receipt']['trial_result'] and r['native_ok']and r['level_data']['from_tray']
    assert old['case']==new['case'] and old['model']==new['model']and old['evaluator']==new['evaluator']
    for k in ('wire_contact.json','harness.json','start/live.mjb','start/carry.npz','pickup/depth.npz'):
        assert sha(a/k)==sha(b/k),k
    assert {k:x for k,x in read(a/'input.json').items()if k!='source'}=={k:x for k,x in read(b/'input.json').items()if k!='source'}
    summary=lambda x:dict(grade=x['grade'],mech=x['mechanical_observation'],seconds=x['elapsed'],
        max_N=max(x['forces']['峰N']),peak_N=x['forces']['峰N'],peak_100ms_N=x['forces']['窗口峰100msN'],
        over30_s=x['forces']['任一超30秒'],over15_s=x['forces']['任一超15秒'],alarms=len(x['alarms']),
        seat_min_N=x['force_check']['stop_min_N']if x['force_check']else None)
    agreement=[]
    if tag=='A_L05':
        for r in ('提前','接续'):
            agreement.append(paired(b,first/r/'A'/tag))
    report=dict(case=tag,source=[sha(f)for f in records],code=sha(Path(__file__)),input_equal=True,
        agreement=agreement,primary=summary(old),early=summary(new),earlier_windows=record_if_ready(a,v/'地面/逐抓载荷'),early_windows=record_if_ready(b,v/'提前验证/地面/逐抓载荷'))
    out=v/'提前验证/同来料';out.mkdir(exist_ok=True,parents=True)
    (out/(tag+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
    print(tag,summary(old),summary(new),[(x['steps'],x['all_equal'])for x in agreement])
if __name__=='__main__':
    assert __debug__;compare(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
