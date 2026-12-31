"""Second-grasp causal experiment only. Failed trajectories end at the
last fully recorded step. They must never be treated as successful turns."""
from 进度 import *
from scipy.spatial.transform import Rotation
from 试段 import points

def run(v='P54',t='C_L03',start=28):
    p,g,o=paths(v,t);f=p/'finish'
    sense=read(p/'pickup/parameters.json')['socket']
    R=np.array(sense)[:3,:3]
    station=f/('trajectory.csv.at_'+str(start))
    table={}
    modes=['exact','arrest','float_rim','pivot','tilt','mid_floating',
           'axial_only','guide_center','grip_center','resume_turn','smooth_entry','capture_once']
    for mode in modes:
        x,d,note=points(v,t,start,start,mode)
        reg=read(x/'登记.json');r=read(d/'receipt.json')
        status=read(d/'run.json')
        assert r['registration']==sha(x/'登记.json') and not r['scored']and not reg['from_tray']
        assert reg['inputs']==read(points(v,t,start,start,'exact')[0]/'登记.json')['inputs']
        assert reg['inputs']['finish/'+station.name]==sha(station)==r['source']
        assert not status['warnings']and reg['start']==start==reg['end']
        h=raw(d/'thread.f64',18);b=raw(d/'2.f64',22);z=raw(d/'trace.csv.poses',31)
        assert len(h)==len(b)==len(z)and len(h)>768
        completed=status['code']==0
        rows=lines(d/'trace.csv.forces');events=lines(d/'trace.csv.events')
        if completed:assert len(rows)==1 and int(rows[0]['steps'])==len(b)
        else:assert not rows and 'B4 geometric' in status['decision']
        u=R.T@Rotation.from_quat(np.roll(z[-1,25:29],-1)).as_matrix()[:,2]
        tilt=float(np.degrees(np.arctan2(np.linalg.norm(u[:2]),u[2])))
        tips=b[:,[19,13,7]]
        tsum=np.cumsum(np.vstack((np.zeros((1,3)),tips)),axis=0)
        avg=(tsum[768:]-tsum[:-768])/768.
        files=['2.f64','trace.csv.guard','trace.csv.sensing','trace.csv.poses','trace.csv.mesh','thread.f64']
        streams={k:sha(d/k) for k in files}
        if mode=='exact':
            diag=read(o/'求解中止.json')
            assert all(z['rows']>0 and z['repeat']==streams[k]for k,z in diag['matched'].items())
        record=lines(d/'trace.csv')
        speed={}
        values=['command_x','command_y','command_z','command_angle','hand_angle']
        if len(record)>1:
            T=np.array([float(a['t'])for a in record]);assert np.all(np.diff(T)>0)
            for k in values:
                q=np.array([float(a[k])for a in record])
                if k.endswith('angle'):q=np.degrees(np.unwrap(q))
                speed[k]=float(np.max(np.abs(np.diff(q)/np.diff(T))))
        table[mode]=dict(code=status['code'],reason=status['decision'],turn_complete=completed,n=len(b),
            input=sha(x/'登记.json'),command=reg['program']['program'],raw=streams,
            peak_N=tips.max(0).tolist(),avg100_N=avg.max(0).tolist(),
            tilt_end_deg=tilt,peak_thread_N=float(h[:,9].max()),min_gap_mm=float(h[:,17].min()),
            body_mm=float(h[-1,16]),body_change_mm=float(h[-1,16]-h[0,16]),
            collar_rel_deg=float(np.degrees(b[-1,3]-b[0,3])),alerts=len(events),
            fixture=int((b[:,[21,15,9]]>0.).any(1).sum()),sampled_speed_mm_or_deg_s=speed)
    assert table['smooth_entry']['raw']==table['capture_once']['raw']
    assert max(table['capture_once']['sampled_speed_mm_or_deg_s']['command_'+k]for k in 'xy')<=1.5001
    where=O/v/'轨道次抓复核.json'
    write(where,dict(version=v,trial=t,graded=False,tray=False,station=start,base=sha(station),
              reader=sha(Path(__file__)),results=table))
    for k in ('exact','arrest','resume_turn','smooth_entry','capture_once'):
        a=table[k]
        print(k,a['n'],np.round([a['body_change_mm'],a['collar_rel_deg'],a['tilt_end_deg'],a['peak_thread_N'],max(a['peak_N'])],4))
if __name__=='__main__':
    assert __debug__;run()
