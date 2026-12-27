"""Static functional gauges only. Each placement is independent. No traversal."""
from 几何库 import *
from j599.gauge import Clearance
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
def move(s,z):return s.translate((0.,0.,z))
def intersect(a,b):
    # One thread per operation avoids flooding an in-use workstation.
    op=BRepAlgoAPI_Common();op.SetRunParallel(False)
    from OCP.TopTools import TopTools_ListOfShape
    q=TopTools_ListOfShape();q.Append(a.wrapped);op.SetArguments(q)
    w=TopTools_ListOfShape();w.Append(b.wrapped);op.SetTools(w);op.SetFuzzyValue(1.e-7)
    op.Build()
    if not op.IsDone():raise RuntimeError("CAD Boolean failed")
    x=cq.Shape.cast(op.Shape())
    return float(sum(u.Volume(1.e-6) for u in x.Solids()))
def main():
    p=load('P26_housing');a=load('S20_housing');n=load('P26_coupling_ring')
    report=[]
    def test(k,A,B,positive=False):
        t=time.time()
        vol=intersect(A,B)
        print(k,round(vol,10),round(time.time()-t,2),flush=True)
        rec={'case':k,'common_volume_mm3':vol,'expected_interference':positive,'matches':bool(vol>1.e-6)==positive}
        report.append(rec)
        (root/'验证/几何/实体检具.json').write_text(json.dumps(report,indent=2))
    # Key depth, stop at shoulder, miss by one and three degrees.
    for D,ang in [(4.1,0.),(4.1,.4),(4.1,.46),(4.1,-1.),(4.1,3.),(4.1,72.),(15.0114,0.),(15.0314,0.)]:
        test(f'guides_{D:.4f}_{ang:.2f}',a,move(rotation(p,ang),-D),abs(ang)>.43 or D>S['shoulder']+.001)
    # Check shoulders and free stroke in isolation. No hidden end stop at midpoint.
    for sh in [-.015,0.,.47,1.,1.015]:
        test('captive_%.3f'%sh,p,move(n,sh),sh<0 or sh>1)
    # Contact-free, and two independently overclosed *individual* tooth gauges.
    a0=cq.importers.importStep(str(data/'CAD/Tooth_external.step')).val()
    b0=cq.importers.importStep(str(data/'CAD/Tooth_internal.step')).val()
    # Check one end at first contact by a thin gap and a clearly engaged clash.
    t=Clearance()
    for ang in [14.,53.5]:
        ns=rotation(b0,-ang);D0=t.first(math.radians(ang))
        for bump in [-.005,.045]:
            test(f'thread_{ang}_{bump:+.3f}',a0,move(ns,-D0-bump),bump>0.)
    # Metal seat and matching red-band coverage tested separately.
    for folder,components in [('P26',['pin','lip','collet']),('S20',['sleeve','hood','leaf','collet'])]:
        items=[load(folder+'_'+c) for c in components]
        for j,v in enumerate(items):
            for i in range(j):
                test(f'{folder}_{components[i]}_{components[j]}',v,items[i])
    assert all(x['matches'] for x in report),[x for x in report if not x['matches']]
if __name__=='__main__':main()
