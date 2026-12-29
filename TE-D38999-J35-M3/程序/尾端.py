"""Rear M37x1 accessory interface. It NEVER participates in mating-thread contacts."""
from 几何库 import *
class Tail:
    outer=True
    minor=S['rear_root_r'];pitch_r=S['rear_pitch_r'];major=S['Rrear']
    length=S['rear_thread_length']
    def eval(self,a,b,t,extra=0.):
        r=self.minor+a*(self.major-self.minor)+extra*(a-1)
        gain=(r-self.minor)/(self.major-self.minor)
        q=(2*b-1)*(.25-(r-self.pitch_r)/math.sqrt(3))
        z=(1-t)*(.065+.40*gain)+t*(self.length-.07-.53*gain)
        th=(z-q)*2*pi
        return np.stack(np.broadcast_arrays(r*np.cos(th),r*np.sin(th),z),axis=-1)
def one(socket):
    vv=Tail()
    if socket:vv.length=S['socket_rear_thread_length']
    L=vv.length+S['rear_land'];ri=15.94;R=S['rear_end_r']
    base=prof([(ri,0),(vv.minor,0),(vv.minor,vv.length),(R,vv.length+.04),(R,L),(ri,L)])
    # Each longitudinal tooth is cut by a V notch, a manufacturing approximation.
    n=S['rear_teeth'];d=.70; h=d*math.tan(math.radians(50.))
    tool=cq.Workplane('YZ',origin=(15.5,0,0)).polyline([(0,L-d),(-1.5*h,L+d/2),(1.5*h,L+d/2)]).close().extrude(3.5).val()
    base=base.cut(*[rotation(tool,90+(i+.5)*360/n) for i in range(n)])
    print('end valid',base.isValid(),flush=True)
    sw=tooth_build(vv,.024,n=(26,64,415))
    print('helix valid',sw.isValid(),flush=True)
    rear=base.fuse(sw,tol=5e-7)
    print('fused valid',rear.isValid(),len(rear.Solids()),flush=True)
    if socket:
        shape=rear.rotate((0,0,0),(1,0,0),180).translate((0,0,-S['socket_length']+L))
        export('S20_rear',shape,'socket','aluminum','#b8bfc4')
    else:
        shape=rear.translate((0,0,S['plug_length']-L))
        export('P26_rear',shape,'plug','aluminum','#b8bfc4')
if __name__=='__main__':
    if 'socket' in sys.argv or len(sys.argv)==1:one(True)
    if 'plug' in sys.argv or len(sys.argv)==1:one(False)
