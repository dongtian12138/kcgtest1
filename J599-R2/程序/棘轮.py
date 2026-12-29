"""Molded asymmetric face ratchets and a four-wave metal washer.
This implements a reference stack, not a part-specific manufacturer's drawing.
"""
from 几何库 import *
from 牙体 import patch
from OCP.BRepLib import BRepLib
from j599.ratchet import depth,lift,wave_bounds
L=config['ratchet'];U=S['grip']
def angular_strip(ri,ro,sections,low,high,ns=10):
    # Each strip is partitioned on a crest/valley. Quintic splines match the
    # analytic face heights; no stair steps or interpenetrating wedges.
    faces=[]
    for a,b in zip(sections[:-1],sections[1:]):
        t=np.linspace(a,b,ns)[:,None];f=np.linspace(0.,1.,6)[None,:]
        c=np.cos(t);s=np.sin(t)
        z0=low(t);z1=high(t)
        assert (z0<z1).all()
        for j in range(4):
            rr=ri if j==0 else (ro if j==1 else ri+(ro-ri)*f)
            z=(z0+(z1-z0)*f)if j<2 else (z0 if j==2 else z1)
            xyz=np.stack(np.broadcast_arrays(c*rr,s*rr,z),-1)
            faces.append(patch(xyz[::-1] if j in (0,3)else xyz))
    shell=cq.Shell.makeShell(faces)
    assert shell.Closed(),'sewing'
    solid=cq.Solid.makeSolid(shell)
    assert BRepLib.OrientClosedSolid_s(solid.wrapped)
    assert solid.isValid() and solid.Volume()>0
    return solid
def wave(psi=0.,setback=0.):
    a,b=wave_bounds(psi,setback)
    n=L['wave_count'];t=L['wave_thickness'];A=.5*(b-a-t)
    assert A>0.
    def low(angle):return (a+A)+A*np.cos(n*(angle+psi))
    return angular_strip(L['wave_ri'],L['wave_ro'],np.linspace(0,2*pi,n*8+1),low,lambda x:low(x)+t,16)
def disk(first):
    n=L['count'];r=L['face_ri'];R=L['face_ro'];z=L['face_start']
    limits=2*pi/n*np.r_[np.stack([np.arange(n),np.arange(n)+L['broad_fraction']],axis=1).ravel(),n]
    def face(t):return z+depth(t)
    if first:return angular_strip(r,R,limits,lambda t:t*0+L['wave_high'],face)
    return angular_strip(r,R,limits,face,lambda t:t*0+21.69)
def moving():
    ring=disk(True);N=L['n_dogs']
    tabs=[keyed(L['face_ro']-.13,L['dog_r'],L['dog_width'],20.16,20.765,j*360./N) for j in range(N)]
    print('rotor sewn',len(ring.Faces()),flush=True)
    return ring.fuse(*tabs,tol=1.e-7)
def stator():
    ring=disk(False)
    # A dark polymer rear collar with internal snap sectors. The groove anchors
    # these sectors against the wave force. A single lug transmits static torque.
    R=L['cap_radius'];e=L['retainer_top'];c=L['cap_start'];a,b=L['stop_groove']
    shape=prof([(19.063,21.24),(19.64,21.24),(19.64,21.615),(21.20,21.615),
                (21.20,c),(R-.10,c),(R,c+.10),(R,e-.19),(R-.19,e),
                (19.7,e),(19.20,e-.10),(18.845,e-.22),(18.845,22.65),(19.063,22.42)])
    # Split hooks share radial relief with the master lug through the unhooked sectors.
    m=L['snap_tabs']
    hook=prof([(19.14,a+.075),(18.755,a+.075),(18.605,a+.17),(18.605,b),(19.14,b)],angle=52.)
    shape=shape.fuse(*[rotation(hook,(j+.5)*360./m-26)for j in range(m)]).clean()
    # Rounded relief cuts separating adjacent snap fingers, leaving the aft hoop intact.
    tools=[]
    for j in range(2*m):
        ang=j*360./(2*m)+12.
        slot=cq.Solid.makeBox(1.05,.33,.98,V(18.22,-.165,21.12))
        tools.append(rotation(slot,ang))
    shape=shape.cut(*tools)
    keyway=keyed(18.25,L['key_top']+.084,L['key_width']+.12,20.72,22.65,L['key_angle'])
    shape=shape.cut(keyway)
    print('stator collar',len(shape.Solids()),shape.isValid(),flush=True)
    return ring.fuse(shape,tol=1.e-7)
if __name__=='__main__':
    for code,f,group,m,color in [('wave',wave,'wave','steel','#87949f'),('moving',moving,'drive','polymer','#707871'),('fixed',stator,'plug','polymer','#23292a')]:
        if len(sys.argv)==1 or code in sys.argv:
            s=f()
            export('P26_'+code,s,group,m,color)
