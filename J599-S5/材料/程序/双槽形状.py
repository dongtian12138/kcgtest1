"""Cambered split cylindrical socket, free dimensions in mm.
Slots are cut BEFORE forming. Shift the centers so that the root curvature is
retained at the contact and the width across the mouth equals the target.
"""
import cadquery as cq,math
def split_leaf(B):
    rb=B['leaf_base_r'];R=rb+B['leaf_t'];x=B['slot_width']/2
    r=B['leaf_r'];start=B['leaf_start'];n=B['leaf_s'];s=n+B['leaf_axial_flat']
    d=B['leaf_end'];a=r-rb
    assert 0<x<rb and x+a>0 and R<B['cup_shell_inner']
    def section(z,c,ri):
        y=math.sqrt(ri*ri-x*x);v=math.sqrt(R*R-x*x)
        return (cq.Workplane("XY",origin=(c,0,-z)).moveTo(x,-v)
               .threePointArc((R,0),(x,v)).lineTo(x,y)
               .threePointArc((ri,0),(x,-y)).close().val())
    L=[section(start,a,rb+B['leaf_mouth_r']-r),section(n,a,rb),
            section(s,a,rb),section(d,0.,rb)]
    out=cq.Solid.makeLoft(L,ruled=True).clean()
    assert out.isValid() and len(out.Solids())==1
    return out

def line_load(B,center,line_width=.065):
    """Smooth transverse patch on the inside. Same quadrature for force and pickup.
    The finite width is a discretisation choice, not an optical measurement.
    """
    import numpy as np
    rb=B['leaf_base_r'];r=B['leaf_r'];t=B['leaf_t']
    M=B['leaf_start'];n=B['leaf_s'];s=n+B['leaf_axial_flat'];d=B['leaf_end']
    def weights(part,pos,F,q,nodes):
        if part!='leaf':return center(part,pos,F,q,nodes)
        c=np.interp(q,[M,s,d],[r-rb,r-rb,0.])
        ri=np.interp(q,[M,n],[rb+B['leaf_mouth_r']-r,rb])
        # On the leading edge select the lateral triangle, not the end face.
        Z=pos[F]
        idx=np.where((Z.min(1)<=q+1.e-9)&(Z.max(1)>q+1.e-9))[0]
        w=np.zeros(len(nodes))
        for i in idx:
            cut=[]
            for j in range(3):
                a,b=F[i,j],F[i,(j+1)%3]
                if (pos[a]<=q+1.e-9)==(pos[b]<=q+1.e-9): continue
                u=np.clip((q-pos[a])/(pos[b]-pos[a]),0.,1.)
                cut.append((a,b,u,(1-u)*nodes[a]+u*nodes[b]))
            assert len(cut)==2
            x,y=cut[0][-1],cut[1][-1]
            mid=.5*(x+y)
            if np.hypot(mid[0]-c,mid[1])>.5*(ri+rb+t):continue
            length=np.linalg.norm(y-x)
            if length<1.e-13:continue
            for t0 in (.5-.5/math.sqrt(3),.5+.5/math.sqrt(3)):
                v=x[1]+t0*(y[1]-x[1])
                f=length*.5*math.exp(-.5*(v/line_width)**2)
                for (a,b,u,_),fac in zip(cut,[1.-t0,t0]):
                    w[a]+=fac*f*(1.-u);w[b]+=fac*f*u
        w[w<1.e-13]=0.
        assert w.sum()>0.,q
        w/=w.sum()
        assert abs(w@pos-q)<2.e-7
        return w
    return weights
