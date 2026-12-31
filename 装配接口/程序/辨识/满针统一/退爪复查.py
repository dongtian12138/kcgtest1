"""Geometry cross-check for an unscored re-grip. Infinity-plane bounds
are one-sided. A negative one does not establish contact with the flange."""
from 余隙 import *
from 试段 import idname
def run(v,t,start,end,parent,candidate,*args):
    d=D/v/'同抓'/parent/candidate
    name=idname(t,start,end)
    a=O/v/'同抓'/parent/candidate/(name+'.json')
    m=read(a)
    ref=d/name/'记录'
    assert m['entry']['source_mode']==parent and not m['scored']and sha(ref/'receipt.json')==m['receipt']
    z=floor(v,t,start,end,d,'full'in args)
    check=raw(ref/'2.f64',22)
    assert m['fixture']==int(np.count_nonzero(np.max(check[:,[9,15,21]],axis=1)>0.))
    assert len(check)==m['steps']
    h=D/v/'同抓'/parent/candidate/name/'记录'
    maxnorm=float(np.max(check[:,[9,15,21]]))
    width='每步'if'full'in args else '每32步'
    r=dict(source=sha(a),reader=sha(Path(__file__)),method=sha(HERE/'余隙.py'),points=z,rate=width,fixture=m['fixture'],max_signal=maxnorm,
           min_plane_mm=min(min(i['lower'])for i in z),translated_mm=min(min(i['projected_to_stop'])for i in z),
           sample=sha(h/'trace.csv.poses'),manifest=sha(h/'thread.f64'),grade=False)
    w=O/v/'松手检查'/candidate/(name+'-'+width+'.json')
    write(w,r)
if __name__=='__main__':assert __debug__;run(*sys.argv[1:3],*map(int,sys.argv[3:5]),*sys.argv[5:])
