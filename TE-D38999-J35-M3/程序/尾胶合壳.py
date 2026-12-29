"""Rear wire seals and face bosses for the TE variant."""
from 几何库 import *
A=np.c_[read_axes(),np.zeros(128)]
def array_cut(blank,tool):
    return blank.cut(*[tool.translate(tuple(v)) for v in A])
def rear(code,sign,lo,hi):
    side='plug' if sign>0 else 'socket'
    outer=15.7734
    # Reference CAD provides the exit diameter but no passage to the crimp.
    # Keep real open holes, a throat, and a small rear flare.
    ref=S['exit']
    rt=ref['throat_r'];re=ref['outer_r']
    cutter=prof([(0,lo-.04),(.54,lo-.04),(.54,hi-.88),(rt,hi-.55),
                 (rt,hi-.34),(re-.09,hi-.04),(re,hi),(re,hi+.06),(0,hi+.06)],sign)
    grommet=array_cut(cylinder(outer,sign*lo,sign*hi),cutter)
    export(code+'_grommet',grommet,side,'seal','#38746a')
    edge=prof([(outer,lo),(15.94,lo),(15.94,hi-.12),(15.85,hi),(outer,hi)],sign)
    export(code+'_insulator_rim',edge,side,'insulator','#d5dec8')

def join():
    for name in ['P26','S20']:
        a,b=load(name+'_housing'),load(name+'_rear')
        ref=sum(shapeProps(x)['volume_mm3']for x in (a,b))
        s=a.fuse(b,tol=2.e-7)
        assert s.isValid() and len(s.Solids())==1
        dest=data/'CAD'/(name+'_one_piece.step')
        cq.exporters.export(s,str(dest))
        r=cq.importers.importStep(str(dest)).val()
        err=shapeProps(r)['volume_mm3']/ref-1
        assert abs(err)<1.e-6 and r.isValid()and len(r.Solids())==1
        (root/'验证/几何'/(name+'_one_piece.json')).write_text(json.dumps(dict(valid=True,solids=1,rel_error=err),indent=2))
        print(name,'integral body rel err',err,flush=True)
if __name__=='__main__':
    if 'rear'in sys.argv:
        rear('P26',1,23.20,31.0)
        rear('S20',-1,23.30,31.50)
    if 'join'in sys.argv:join()
