"""Isolated m10 A load/return with a rounded rear edge of the face plate.
Only the corner changes. No global rig, preload, phase, μ or velocity input.
"""
from 平衡回程 import Cell,fields,case
from 材料参数 import *
from 轴对称 import closest
def round_edge(z,rho=.010):
    R=B['bore_d']/2;h=B['cup_entry'];cut=z.cut.copy()
    assert np.allclose(cut[2],[R,-h]) and 0<rho<.15
    a=R+rho;b=-h+rho;t=np.linspace(-.5*np.pi,-np.pi,33)
    arc=np.c_[a+rho*np.cos(t),b+rho*np.sin(t)]
    z.cut=np.vstack([cut[:2],arc,cut[3:]])
    plain=z.inside;angle=(t[:-1]+t[1:])*.5
    normals=np.vstack([np.cos(angle),np.sin(angle)])
    limit=rho*math.cos(np.pi/128)
    def inside(p,D):
        out=plain(p,D)
        x=p[:,0]-a;y=p[:,1]-b-D
        local=out&(x<=0.)&(y<=0.)
        if local.any():
            v=np.c_[x[local],y[local]]
            out[local]=(v@normals<limit).all(1)
        return out
    z.inside=inside
def solve():
    label='A_R010';folder=root/'反肩圆角';folder.mkdir(exist_ok=True)
    cell=Cell('empty');z=cell.model
    round_edge(z)
    snap=build/(label+'_partial.npz')
    _,turn=case('empty',14.76,1);i0=turn['index'];x=cell.warm['x%d'%i0]
    up0=cell.up;D=up0[:,0];down0=cell.warm['down']
    gap=B['cup_entry']-.010-float(np.max(cell.warm['deepest'][:i0+1]))
    assert gap>0.
    # The common loading prefix is out of reach of the new fillet. The
    # terminal pose of the prefix is solved again with the new obstacle.
    steps=list(range(i0,len(D)))+list(range(len(D)-1,-1,-1))
    prefix=np.c_[up0[:i0],np.maximum(up0[:i0,1],0.),np.minimum(up0[:i0,1],0.),np.full(i0,-1)]
    assert min(prefix[:,1])>=0.
    y=[];elapsed=0.;refine=[]
    if snap.is_file():
        data0=np.load(snap);x=data0['x'];y=list(data0['rows']);elapsed=float(data0['elapsed']);refine=list(data0['refine'])
    begin=time.monotonic();worst=None;W=0.
    print(label,len(steps),'resume',len(y),flush=True)
    for k,j in enumerate(steps):
        if k<len(y):continue
        d=D[j]
        try:x,a=z.solve(x,d,maxiter=500)
        except RuntimeError as exc:
            if not k:raise
            print(label,'subdivide',j,exc,flush=True)
            refine.append(j)
            for v in np.linspace(D[steps[k-1]],d,3)[1:]:
                x,a=z.solve(x,float(v),maxiter=550)
        if k==0:
            assert abs(up0[j,1]-a['force_N'])<1.e-5 and abs(up0[j,2]-a['energy_Nmm'])<1.e-8
        dep,n,_=closest(z.T@x,z.cut,z.inside,d)
        f=dep*n[:,1]*z.kp*z.cw
        y.append([a[v]for v in fields]+[sum(f[f>0]),sum(f[f<0]),a['iter']])
        if k>=len(D)-i0 and (worst is None or a['force_N']<W):
            worst=x.copy();W=a['force_N']
            old=build/(label+'_worst.npz')
            if not old.is_file() or float(np.load(old)['W'])>W:
                np.savez_compressed(old,W=W,D=d,x=worst)
        if k%5==0 or k+1==len(steps):
            dur=elapsed+time.monotonic()-begin
            tmp=snap.with_suffix('.tmp')
            with tmp.open('wb')as f:np.savez(f,x=x,rows=y,elapsed=dur,refine=refine)
            tmp.replace(snap)
            print(label,k,round(float(d),6),'N',round(a['force_N']*128,4),'s',round(dur,1),flush=True)
    y=np.asarray(y)
    up=np.vstack([prefix,y[:len(D)-i0]]);down=y[len(D)-i0:][::-1]
    n=B['count']
    assert np.allclose(up[:,0],D) and np.allclose(down[:,0],D)
    assert np.max(abs(x-z.x))<1.e-5 and min(y[:,3])>0.
    vals=np.c_[D,up[:,1:3]*n,down[:,1:3]*n,down[:,8:10]*n,up0[:,1]*n,down0[:,1]*n]
    np.savetxt(folder/'尖角与圆角.csv',vals,delimiter=',',comments='',fmt='%.13g',
     header='D_mm,round_up_N,round_up_U_Nmm,round_down_N,round_down_U_Nmm,round_positive_N,round_negative_N,sharp_up_N,sharp_down_N')
    np.savez_compressed(folder/'平衡样本.npz',fields=list(fields)+['positive_N','negative_N','iterations'],up=up,down=down,cut=z.cut)
    j=int(down0[:,1].argmin())
    def info(L,R):
        i=int(R[:,1].argmin())
        return dict(D_at_min_mm=float(D[i]),min_N=float(n*R[i,1]),loading_peak_N=float(n*max(L[:,1])),
            shoulder_N=float(n*L[-1,1]),at_old_min_D_N=float(n*R[j,1]),
            cycle_work_Nmm=float(n*trapz(L[:,1]-R[:,1],D)),min_J=float(min(min(L[:,3]),min(R[:,3]))),
            peak_penetration_um=1000*float(max(max(L[:,4]),max(R[:,4]))),max_residual_N=float(max(max(L[:,5]),max(R[:,5]))))
    summary=dict(mesh=10,variant='empty',G_MPa=1.,lips=n,radius_mm=.010,chords=32,
        chord_error_um=10*(1-math.cos(np.pi/128)),step_mm=float(D[1]-D[0]),shared_initial_loading_rows=i0,
        recalculation_start_mm=float(D[i0]),minimum_distance_to_fillet_before_start_mm=gap,
        solved_loading_rows=len(D)-i0,solved_return_rows=len(D),additional_substeps_at_indices=[int(j)for j in refine],
        old_min_D_mm=float(D[j]),end_displacement_error_mm=float(np.max(abs(x-z.x))),sharp=info(up0,down0),rounded=info(up,down))
    dump(folder/'圆角对照.json',summary)
    snap.unlink(missing_ok=True)
    print('done',summary)
if __name__=='__main__':solve()
