"""Optical slip only requests a brake. A later proof and the original
protective supervisor remain independent. Returns no acceptance bit."""
import math,numpy as np
from 腕机估角 import scan,wrap
from 后环测高 import points
class OpticalBrake:
    def __init__(self,empty,center,fit,profile,rays):
        self.empty=empty;self.center=center;self.fit=fit;self.length=profile[0];self.rays=rays
        origin,basis,_,_=fit(points(empty,center),True)
        self.axes=np.eye(4);self.axes[:3,:3]=basis;self.axes[:3,3]=origin
        self.stroke=None;self.prior=None;self.uncertainty=None
        # A lateral loss of half the width of a flat on the coupling nut.
        radius,width=(23.6728,6.35)if profile[0]==31. else (23.75,6.28)
        self.limit=math.degrees(math.asin(.5*width/radius))
        self.nut=0.;self.hand=0.;self.latched=False
    def observe(self,raw,op,when):
        if op!=self.stroke:
            self.stroke=op;self.prior=None;self.latched=False;self.hand=self.nut=0.
        x=scan(raw,self.empty,self.center,self.axes,self.length,self.fit,self.rays)
        x.update(operation=op,stamp=when,physical_margin_deg=self.limit)
        if x['why']!='measured':
            self.prior=None;self.hand=self.nut=0.
            x['brake']=self.latched
            return x
        old=self.prior;self.prior=x
        if old is None or when-old['stamp']>.30:
            self.uncertainty=x['sector_delta'];self.hand=self.nut=0.
        else:
            self.hand-=wrap(x['roll']-old['roll'],360.)
            self.nut+=wrap(x['angle']-old['angle'])
            uncertainty=self.uncertainty+x['sector_delta']+.5
            loss=self.hand-self.nut
            self.latched=self.latched or (loss>self.limit+uncertainty and self.hand>self.limit)
            x.update(hand_deg=self.hand,nut_deg=self.nut,loss_deg=loss,exclusion_deg=uncertainty)
        x['brake']=self.latched
        return x
