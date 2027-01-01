"""Probe geometry at every integration step during the early regrasp.
This additional enclosure cannot replace or loosen the official bound."""
from 步间界限 import *
def review(v,t,s,first,last):
    root=D/v/s;entry=root/'记录';file=O/v/(s+'.json')
    doc=read(file);assert not doc['score'] and doc['inputs']==sha(root/'登记.json')
    p,_,o=paths(v,t)
    hand=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));data=mj.MjData(hand);load(hand,data,p)
    poses=get(v,entry/'trace.csv.poses',31);force=get(v,entry/'2.f64',22)
    rows=[r for r in lines(entry/'trace.csv.forces') if int(r['index'])>=0]
    assert len(poses)==len(force)==sum(int(r['steps'])for r in rows)
    assert all(hashlib.sha256(x).hexdigest()==doc['streams'][k]['sha']for k,x in (('trace.csv.poses',poses),('2.f64',force)))
    origins=np.r_[0,np.cumsum([int(r['steps'])for r in rows])]
    op=[int(r['index'])for r in rows]
    a=max(0,origins[op.index(first)]-1);b=min(len(poses),origins[op.index(last)+1]+1)
    u=poses[a:b,1:];assert np.allclose(np.diff(poses[a:b,0]),1./7680.,atol=1.e-10)
    mat,checks,sections=distance(hand,data,u);D0=mat[:,:,0]
    hold=bounded(hand,data,u,D0)
    closest=int(a+np.argmin(D0)//3)
    row=op[np.searchsorted(origins,closest,side='right')-1]
    note=dict(source=sha(Path(__file__)),scored=False,pilot=sha(file),case=t,version=v,
          model=sha(p/'start/live.mjb'),span=[first,last],rows=[int(a),int(b)],poses=len(u),
          pairs=checks,convex_parts=sections,fixed_plates=256,
          collision_force_N=float(force[a:b,[21,15,9]].max()),min_sample_mm=D0.min(0).tolist(),
          negative=int(np.count_nonzero(D0<0.)),minimum_time_s=poses[closest,0],minimum_op=row,
          bracket=hold,reader=sha(HERE/'法兰间距.py'),checker=sha(HERE/'法兰间距.cpp'),
          kernel=sha(HERE/'有限面间隙.hpp'),bound=sha(HERE/'步间界限.py'))
    write(O/v/('换抓法兰-'+t+'-'+str(first)+'-'+str(last)+'.json'),note)
    print(v,t,len(u),row,round(note['minimum_time_s'],5),note['collision_force_N'],
            np.round(note['min_sample_mm'],6),np.round(hold['min_lower_bound_mm'],6),hold['unresolved_steps'])
if __name__=='__main__':
    import hashlib
    assert __debug__;review(*sys.argv[1:4],*map(int,sys.argv[4:]))
