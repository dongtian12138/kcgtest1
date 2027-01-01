"""Half-step continuation from the identical warm loading field.
Use all intermediate equilibria down to reunion with the common reversible
branch, then keep the already solved reference points below that branch.
"""
from 平衡回程 import *
def finer(variant,target):
    cell=Cell(variant);u=cell.up;z=cell.model;D=u[:,0]
    stem,spec=case(variant,target,1)
    stem=stem.removesuffix('k1')+'half'
    path=samples/(stem+'.npz');note=result/(stem+'.json')
    if path.is_file() and note.is_file():return
    s=spec['index'];x=cell.warm['x%d'%s];start=time.monotonic()
    m=build/(stem+'_partial.npz')
    y=[];q=[];elapsed=0.
    if m.exists():
        w=np.load(m);x=w['x'];y=list(w['v']);q=list(w['diag']);elapsed=float(w['elapsed'])
    print(stem,'resume',len(y),flush=True)
    for i,h in enumerate(range(2*s,-1,-1)):
        if i<len(y):continue
        j=h//2
        d=D[j] if h%2==0 else .5*(D[j+1]+D[j])
        x,a=z.solve(x,d,maxiter=300)
        val=np.array([a[l]for l in fields])
        if not i:assert abs(val[1]-u[j,1])<1.e-5
        y.append(val)
        err=1.e9
        if h%2==0 and j<len(cell.probes):
            err=float(np.max(abs(x[cell.ids]-cell.probes[j])))
        ok=(d<=14.59 and err<2.e-6 and abs(val[1]-u[j,1])<5.e-6 and abs(val[2]-u[j,2])<1.e-9)
        q.append([h*.5,a['iter'],a['nodes_loaded'],err,float(ok)])
        if h%2==0 and len(q)>=5 and all(row[-1]==1. for row in q[-5::2]) and os.getenv('LIP_ALL_STEPS')!='1':
            for k in range(j-1,-1,-1):y.append(u[k]);q.append([k,-1,-1,0.,-1.])
            break
        if i%8==0:
            with (build/(stem+'.tmp')).open('wb') as fp:
                np.savez(fp,x=x,v=y,diag=q,elapsed=elapsed+time.monotonic()-start)
            (build/(stem+'.tmp')).replace(m)
            print(stem,i,round(d,7),'N',round(a['force_N']*128,5),'sec',round(elapsed+time.monotonic()-start,2),flush=True)
    y=np.asarray(y);q=np.asarray(q)
    assert np.all(np.diff(y[:,0])<0.) and min(y[:,3])>0.
    rows=q[:,1]>=0
    n=B['count'];W=-n*trapz(np.interp(y[:,0],D,u[:,1])-y[:,1],y[:,0])
    spec.update(variant=variant,mesh=10,step_stride=.5,FE_rows_solved=int(sum(rows)),
                lower_equilibrium_rows_reused=int(sum(~rows)),last_independent_depth_mm=float(y[rows][-1,0]),
                cycle_work_same_D_Nmm=float(W),peak_lip_retention_N=float(n*min(y[:,1])),
                peak_at_mm=float(y[y[:,1].argmin(),0]),max_contact_overstep_um=float(max(y[:,4])*1000),
                min_J=float(min(y[:,3])),max_residual_N=float(max(y[:,5])),max_imbalance_N=float(max(y[:,6])),
                elapsed_s=elapsed+time.monotonic()-start)
    np.savez_compressed(path,fields=fields,v=y,diag=q);dump(note,spec)
    m.unlink(missing_ok=True)
    print(stem,spec)
if __name__=='__main__':finer(sys.argv[1],float(sys.argv[2]))
