"""Close the assembly interfaces using reference retainers and rear filler rings.
The latch dimensions are design assumptions, not a reverse-engineered part.
"""
from 几何库 import *
def retainer():
    loc=np.c_[read_axes(),np.zeros(128)]
    for name,side,z,group in [('P26',1,B['pin_z']+.2975*25.4,'plug'),('S20',-1,B['cup_entry']+.621*25.4,'socket')]:
        # The forward tips stop behind the larger collar and surround the crimp barrel.
        a=z+.03
        ring=prof([(.620,a),(.713,a),(.790,a+2.12),(.790,a+3.15),(.682,a+3.15),(.682,a+2.12)],side)
        # Four longitudinal release slots. They end before the common base ring.
        cutter=cq.Solid.makeBox(1.6,.154,2.28,V(0,-.077,min(side*(a-.1),side*(a+2.18))))
        ring=ring.cut(*[rotation(cutter,i*90.) for i in range(4)])
        export(name+'_collet',ring,group,'insulator','#b5bcab',translations=loc)
    for name,side,ri,start,end,group in [('P26',1,15.86,15.06,23.19,'plug'),('S20',-1,S['Rinsert'],16.27,23.29,'socket')]:
        gap=annulus(ri,15.94,side*start,side*end)
        export(name+'_bond',gap,group,'seal','#617069')
def unite():
    # /20 and /26 metal barrels are manufactured in one piece. Keep the original
    # component steps for reuse in metrology, never count the sum twice.
    for name in ['P26','S20']:
        a,b=load(name+'_housing'),load(name+'_rear')
        ref=sum(shapeProps(x)['volume_mm3'] for x in (a,b))
        s=a.fuse(b,tol=2e-7)
        assert s.isValid() and len(s.Solids())==1,(name,len(s.Solids()),s.isValid())
        file=data/'CAD'/(name+'_one_piece.step')
        cq.exporters.export(s,str(file))
        check=cq.importers.importStep(str(file)).val()
        err=shapeProps(check)['volume_mm3']/ref-1
        assert abs(err)<1.e-6 and check.isValid() and len(check.Solids())==1
        print(name,'integral body',err,flush=True)
        (root/'验证/几何'/(name+'_one_piece.json')).write_text(json.dumps(dict(valid=True,solids=1,rel_error=err)))
if __name__=='__main__':
    retainer();unite()

