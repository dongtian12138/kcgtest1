"""Read two aligned grip episodes at a time without simulating extra steps.
Pressure samples never enter control. Compare retained axial feed after
actual opening, direction and load. Require matching command history first.
"""
from pathlib import Path
import sys,json,csv,math
import numpy as np
from 整段复核 import table,read,sha,digest,window
def io(folder,stem='trace.csv'):
    f=folder/(stem+'.forces')
    items=[k for k in table(f)if int(k['index'])>=0]
    data={};i=0
    for q in items:
        n=int(q['steps']);j=int(q['index'])
        assert j not in data;data[j]=(i,i+n,q);i+=n
    return data
def live(p,width):
    return np.memmap(p,'<f8','r',shape=(p.stat().st_size//(8*width),width))
def describe(group,press,turn,previous):
    a,b,stage=group[turn];end=group[turn+5][1];assert end<=len(press)
    # Include closure if available. Positive fixture loads are reported and
    # invalidate the unadjusted resultant comparison in that interval.
    begin=group[turn-3][0]if turn-3 in group else a
    if turn-10 in group:previous=group[turn-10][2]
    def stats(i,j):
        x=press[i:j]
        arm=x[:,[19,13,7]]
        f=x[:,[21,15,9]]
        return dict(steps=j-i,item_peak_N=arm.max(0).tolist(),ms100=window(arm,100),
            fixture_steps=int(np.any(f>0.,axis=1).sum()),fixture_N=f.max(0).tolist(),
            three_fingers=int(np.all(x[:,[17,11,5]]>0,axis=1).sum()),
            torque_ms100_Nm=window(.001*x[:,[20,14,8]].sum(1)[:,None],100)[0])
    hold=group[turn+5][2]
    return dict(index=turn,turn=stats(a,b),grip=stats(begin,end),including_close=begin<a,depth_initial_mm=float(previous['depth1']),
                feed_turn_mm=float(stage['depth1'])-float(stage['depth0']),turn_deg=math.degrees(float(stage['spin1'])-float(stage['spin0'])),
                retained_deg=math.degrees(float(hold['spin1'])-float(previous['spin1'])),depth_mm=float(hold['depth1']),
                retained_mm=float(hold['depth1'])-float(previous['depth1']),stop_at_open_N=float(hold['min_stop']),
                max_stop_N=max(float(q[2]['max_stop'])for k,q in group.items()if turn<=k<=turn+5))
def audit(z,dest,tag):
    v=tag.split('_')[0];e=z/'新策略/终检版'
    p=e/'提前'/v/tag
    first=int(table(p/'trace.csv.forces')[0]['index'])
    trial=(e/'整程'/tag if v=='A'and not (z/'记录'/tag).exists() else z/'记录'/tag)
    prev=trial/'finish'
    assert not read(trial/'input.json')['reuse'] and read(trial/'input.json')['policy']=='L'
    if (p/'receipt.json').exists():
        assert read(p/'receipt.json')['source']==sha(trial/'manifest.json')
        assert read(p/'receipt.json')['station']==first
    ref=io(prev,'trajectory.csv');now=io(p)
    assert min(now)==first and now[first][2]==ref[first][2]
    start=ref[first][0];change=first+12;phase=first+15
    assert sha(prev/f'trajectory.csv.at_{first}')==read(trial/'manifest.json')[f'finish/trajectory.csv.at_{first}']
    for i in range(first,change):assert ref[i][2]==now[i][2],i
    mark=table(p/'trace.csv.shoulder')[0];assert int(mark['measure'])==change
    proof={};base=ref[change][0]-start
    for stem,w in [('guard',78),('sensing',14)]:
        src=prev/('trajectory.csv.'+stem);target=p/('trace.csv.'+stem)
        assert sha(src)==read(trial/'manifest.json')['finish/trajectory.csv.'+stem]
        off=start//32
        n=(start+base)//32-off
        assert digest(src,off,n,w)==digest(target,0,n,w),stem
        proof[stem]=dict(first=off,packets=n,shared=digest(src,off,n,w))
    if v=='A':
        folder=e/'整程'/tag;original=io(folder/'finish','trajectory.csv')
        x=live(e/'整程'/(tag+'-meter')/'2.f64',22)
        assert sha(folder/f'finish/trajectory.csv.at_{first}')==sha(prev/f'trajectory.csv.at_{first}')
        for target,src,w in [('thread.f64',folder/'finish/m2_steps.f64',18),
          ('trace.csv.poses',folder/'finish/trajectory.csv.poses',31),('trace.csv.mesh',folder/'finish/trajectory.csv.mesh',4),
          ('2.f64',e/'整程'/(tag+'-meter')/'2.f64',22)]:
            assert digest(src,start,base,w)==digest(p/target,0,base,w),target
            proof[target]=dict(offset=start,steps=base,shared=digest(src,start,base,w))
    else:
        path=e/'片段'/tag;original=io(path);x=live(path/'2.f64',22)
    y=live(p/'2.f64',22);records=[]
    for t in [phase,phase+15]:
        if t+5 not in now:continue
        u=describe(now,y,t,ref[phase-10][2]);r=describe(original,x,t,ref[phase-10][2])if t+5 in original else None
        if r and t==phase:assert abs(u['depth_initial_mm']-r['depth_initial_mm'])<1.e-9
        records.append(dict(previous=r,revised=u))
    alarms=[q for q in table(p/'trace.csv.events') if int(q['event'])>0]if (p/'trace.csv.events').stat().st_size else []
    data=dict(name=tag,start=first,first_changed_registration=change,matched_steps=base,scored=False,
        program=sha(Path(__file__)),station=sha(prev/f'trajectory.csv.at_{first}'),prefix=proof,records=records,
        build=sha(p.parent/'build.json'),registration=table(p/'trace.csv.shoulder'),supervisor=alarms,
        votes=table(p/'trace.csv.regrasp'),complete_episode=(p/'receipt.json').exists())
    for row in records:
        for name,u in row.items():
            if u:print(tag,name,u['index'],round(u['retained_mm'],6),np.round(u['grip']['item_peak_N'],3),u['grip']['fixture_steps'],u['stop_at_open_N'])
    if data['complete_episode']:
        assert not read(p/'run.json')['warnings']
        data.update(outcome=read(p/'run.json')['decision'],inputs={f:sha(p/f)for f in ['run.json','receipt.json','trace.csv.events','2.f64','trace.csv.forces','trace.csv.shoulder','trace.csv.regrasp']})
        dest.mkdir(exist_ok=True,parents=True)
        (dest/(tag+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    assert __debug__;audit(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
