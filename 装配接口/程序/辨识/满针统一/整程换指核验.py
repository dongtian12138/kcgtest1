"""Recompute the conditional swept flange bound on a new primary.
Nothing here affects the native geometry, guard or outcome."""
from 步间界限 import *
from 封存 import reference_rows
def inspect_span(v,t,start,stop):
    p,m,o=paths(v,t)
    c=read(o/'整程.json');assert sha(p/'result.json')==c['record'] and c['short_verified']
    manifest=read(p/'manifest.json')
    for item in ['start/live.mjb','start/carry.npz','finish/trajectory.csv.forces']:
        assert sha(p/item)==manifest[item]
    hand=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));d=mj.MjData(hand);load(hand,d,p)
    rows=[r for r in lines(p/'finish/trajectory.csv.forces')if int(r['index'])>=0]
    total=np.r_[0,np.cumsum([int(r['steps'])for r in rows])]
    op=[int(r['index'])for r in rows];lo=int(total[op.index(start)]-1);hi=int(total[op.index(stop)+1]+1)
    assert 0<=lo<hi<=total[-1]
    vec=reference_rows(v,t,p/'finish/trajectory.csv.poses',31,lo,hi)
    f=reference_rows(v,t,m/'2.f64',22,lo,hi)
    assert len(f)==len(vec)==hi-lo and abs(np.diff(vec[:,0])-1./7680).max()<1.e-9
    q=vec[:,1:];r,pairs,parts=distance(hand,d,q);g=r[:,:,0]
    box=bounded(hand,d,q,g)
    at,which=np.unravel_index(np.argmin(g),g.shape)
    group=op[np.searchsorted(total,lo+at,side='right')-1]
    record=dict(control=spec(v)['root'],v=v,t=t,score=False,origin=sha(o/'整程.json'),
       start=start,stop=stop,frame_count=len(q),pair_tests=pairs,shapes=parts,plates=256,
       file=sha(Path(__file__)),pose_window=hashlib.sha256(memoryview(vec)).hexdigest(),
       force_column=hashlib.sha256(memoryview(f)).hexdigest(),native_bound_mm=c['geometry']['min_gap_mm'],
       closest_s=float(vec[at,0]),closest_index=group,closest_body_group=int(which),
       flange_peak_N=float(f[:,[9,15,21]].max()),sample_mm=g.min(0).tolist(),interval_enclosure=box,
       reader=sha(HERE/'法兰间距.py'),collision=sha(HERE/'法兰间距.cpp'),kernel=sha(HERE/'有限面间隙.hpp'),
       encloser=sha(HERE/'步间界限.py'))
    write(o/f'换抓法兰-{start}-{stop}.json',record)
    print(v,t,group,len(q),record['native_bound_mm'],np.min(g),min(box['min_lower_bound_mm']),box['unresolved_steps'])
if __name__=='__main__':assert __debug__;inspect_span(*sys.argv[1:3],*map(int,sys.argv[3:]))
