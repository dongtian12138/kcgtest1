"""Construct one arched finger and its keyed-shell array from the same toroidal profile."""
from 几何库 import *
from te38999.shield import radius,sections
def profile():
    t=S['band_thickness'];a=sections
    def point(s,d):return (float(radius(s)-d),float(s))
    w=cq.Workplane('XZ').moveTo(*point(a[0],0.))
    for b,c in zip(a,a[1:]):w=w.threePointArc(point(.5*(b+c),0.),point(c,0.))
    w=w.lineTo(*point(a[-1],t))
    for b,c in zip(a[::-1],a[-2::-1]):w=w.threePointArc(point(.5*(b+c),t),point(c,t))
    return w.close().revolve(7.45,(0,0),(0,1)).val()
if __name__=='__main__':
    f=rotation(profile(),-3.725);n=S['band_segments']
    cq.exporters.export(f,str(data/'CAD/Shield_tab.step'))
    export('P26_shield',repeated(f,n,5),'plug','copper','#b69f79',n)
    export('P26_shield_ring',annulus(17.35,float(radius(sections[-1])),sections[-1],S['band_range'][1]),'plug','copper','#a89771')
