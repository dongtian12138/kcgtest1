"""Two-level audit. A proposed tactile signal uses only acquired samples.
Mechanical contact locations and force/velocity decomposition are compared
afterwards and never define the reported angular trigger."""
from 进度 import *
def periods(w,m,z0,sigma):
    x=w[:,43:46];y=w[:,46:49];q=m[:,5]
    noise=3.*sigma/.0236
    arm=m[:,3]-z0
    n=len(arm)
    if n<25:return []
    torque=np.convolve(arm,np.ones(24)/24.,'valid')
    # Supervisor state available one packet before the new command.
    strength=np.min(y[:-1]-x[:-1]*.45,axis=1)
    good=np.r_[np.zeros(23,dtype=bool),torque>.55+3*sigma]
    good[1:]&=strength>noise
    groups=np.flatnonzero(good)
    pulses=[]
    for ok in np.split(groups,np.flatnonzero(np.diff(groups)>1)+1):
        if len(ok)<24:continue
        a,b=int(ok[0]),int(ok[-1]);angle=float(q[a]-q[b])
        val=np.convolve(strength[a-1:b],np.ones(24)/24.,'valid')
        k=a+23+int(val.argmax())
        pulses.append(dict(start=a,end=b,s=float(w[a,3]),end_s=float(w[b,3]),arc=angle,elapsed=len(ok)/240.,
             peak=float(val.max()),at=float(q[k]),prior=float(q[b]),sustained=bool(angle>=1.98+.20)))
    return pulses

def actual(g,y,c,split,ls,band):
    loc=int(g[0,0])-32-ls
    idx=slice(loc,loc+len(g)*32)
    x=y[idx]
    moments=x[:,[20,14,8]]*.001
    forces=x[:,[19,13,7]]
    t=split[idx].reshape(-1,3,8)[:,::-1].astype(float)
    px=c[idx,:27].reshape(-1,3,9)[:,::-1].astype(float)
    pressure=x[:,[17,11,5]]
    single=(t[:,:,7]==1)&(pressure>0.)&(pressure==x[:,[16,10,4]])
    assert np.max(abs(moments+t[:,:,2]+t[:,:,3]))<2e-6
    def measure(k):
        length=min(768,len(x)-k);z=slice(k,k+length)
        G=-t[z,:,2];W=px[z,:,1]*.001
        cap=G+.45*np.sqrt(np.maximum(0.,W*W-G*G))
        assert np.all(moments[z]<cap+2e-5)
        names=[]
        for i in range(3):
            N=pressure[z,i];u=px[z,i,:];a=t[z,i,:]
            valid=single[z,i]
            # A contact normal and its tangent span an orthogonal basis.
            # Compute a bound only for nonzero tangential work at one point.
            use=valid&(a[:,4]>1.e-4)&(u[:,7]>1.e-6)&(u[:,1]>0.)
            out=dict(coverage=float(valid.mean()),resolved=float(use.mean()),geo=float(G[:,i].mean()),
                actual=float(moments[z,i].mean()),limit=float(cap[:,i].mean()),F=float(forces[z,i].mean()),
                angle_deg=float(np.degrees(x[z,3][-1]-x[z,3][0])))
            if np.any(use):
                U=u[use];A=a[use];M=N[use]
                w=U[:,7]/M
                theta=np.clip(1000.*U[:,8]/(w*A[:,4]),-1.,1.)
                def decomp(normal,friction):
                    b=w*theta*friction
                    d=w*np.sqrt(np.maximum(0.,(1.-theta**2)*(1.-normal**2-friction**2)))
                    return dict(avg=float(b.mean()),width=float(d.mean()))
                out.update(slip_mm_s=float(w.mean()),usage=float((A[:,4]/A[:,5]).mean()),
                    driving=decomp(-1000.*A[:,2]/U[:,1],-1000.*A[:,3]*M/(U[:,1]*A[:,4])),
                    axial=decomp(A[:,0]/M,A[:,1]/A[:,4]),
                    s_mm=float((U[:,2]/M+x[z,2][use]-band).mean()))
            names.append(out)
        return dict(start_s=float(g[0,3]-1./240.+k/7680.),n=length,by_pad=names)
    stride=768
    return [measure(i)for i in range(0,len(x)-stride+1,stride)]

def run(v,t,first,last):
    p,g,o=paths(v,t);base=p/'finish'
    u=raw(base/'trajectory.csv.guard',78);w=raw(base/'trajectory.csv.sensing',14)
    y=raw(g/'2.f64',22);start=round(float(lines(base/'trajectory.csv.forces')[0]['t0'])*1920)
    split=raw(p/'digits.f32.split',24,4)[start:];c=raw(p/'digits.f32.contact',30,4)[start:]
    result=[]
    stamps=lines(base/'trajectory.csv.lock')
    for x in lines(base/'trajectory.csv.forces'):
        j=int(x['index'])
        if not(first<=j<=last and x['act']=='6'):continue
        use=np.flatnonzero(u[:,1]==j);k=next(a for a in stamps if int(a['index'])==j)
        dig=periods(u[use],w[use],float(k['open_Nm']),float(k['sigma_Nm']))
        facts=actual(u[use],y,c,split,0,half(v))
        out=dict(index=j,arc=float(w[use[0],5]-w[use[-1],5]),initial=float(w[use[0],5]),
             spin=float(np.degrees(float(x['spin1'])-float(x['spin0']))),delta=float(x['depth1'])-float(x['depth0']),
             bursts=dig,mechanical=facts,controller_hash=hashlib.sha256(w[use].tobytes()).hexdigest())
        result.append(out)
        print(j,'wrist/nut',round(out['arc'],2),round(out['spin'],3),'signal arc',round(max([a['arc']for a in dig]or[0]),2))
    assert result and result[-1]['index']==last
    write(o/('转位-'+str(first)+'-'+str(last)+'.json'),dict(version=v,trial=t,analysis=sha(Path(__file__)),scope='100 ms; wrench cone is only an upper bound; velocities are single-point estimates; signed error interval does not cover float rounding.',steps=result))
if __name__=='__main__':assert __debug__;run(*sys.argv[1:3],*map(int,sys.argv[3:]))
