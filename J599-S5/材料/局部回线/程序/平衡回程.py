"""Local return library on the original L10 geometry (per cell, per MPa).
No motion/force targets from the torque rig enter the finite element solves.
"""
from 材料参数 import *
if os.environ.get('LIP_REFERENCE')=='1':from 轴对称 import Solid
else:from 轴对称加速 import Fast as Solid
fields=('D_mm','force_N','energy_Nmm','min_J','max_pen_mm','residual_N','reaction_error_N','inner_radius_mm')
def case(v,target,k):
    s=json.loads((data/('L10_'+v+'.json')).read_text())
    j=next(r for r in s if r['target_mm']==target)
    name=v+'_i%03d_k%d'%(j['index'],k)
    return name,j
class Cell:
    def __init__(self,v):
        self.variant=v
        self.warm=z=np.load(data/('L10_'+v+'.npz'),allow_pickle=False)
        self.up=z['up'];self.probes=z['probes'];self.ids=z['indices']
        self.model=Solid('lip',10,kp=12000.,beta=.25,vol_log=True,socket_metal=v=='socket')
        assert np.allclose([self.model.begin,self.model.end],self.up[[0,-1],0])
    def march(self,target,step=1,share=True):
        stem,turn=case(self.variant,target,step)
        path=samples/(stem+'.npz')
        note=result/(stem+'.json')
        if note.is_file() and path.is_file():return
        up=self.up;D=up[:,0]
        z=self.model
        s=turn['index'];x=self.warm['x%d'%s]
        assert abs(D[s]-turn['turn_D_mm'])<1.e-10
        memo=build/(stem+'_partial.npz')
        y=[];diag=[];elapsed=0.
        if memo.is_file():
            with np.load(memo,allow_pickle=False)as p:
                x=p['x'];y=list(p['v']);diag=list(p['diag']);elapsed=float(p['elapsed'])
        print(stem,'loaded',turn,'resume',len(y),flush=True)
        tic=time.monotonic()
        order=list(range(s,-1,-step))
        if order[-1]:order.append(0)
        retries=0
        for k,j in enumerate(order):
            if k<len(y):continue
            try:x,a=z.solve(x,D[j],maxiter=200)
            except RuntimeError as e:
                if not k:raise
                # Reduce only the failing increment, and preserve the event.
                retries+=1
                print(stem,'subdivide',j,e,flush=True)
                mid=np.linspace(D[order[k-1]],D[j],2*step+1)[1:]
                for dep in mid:x,a=z.solve(x,float(dep),maxiter=300)
            val=np.array([a[f] for f in fields])
            if not k:
                assert abs(val[1]-up[j,1])<1.e-5 and abs(val[2]-up[j,2])<1.e-7
            y.append(val)
            err=1.e9
            if j<len(self.probes):
                err=float(np.max(abs(x[self.ids]-self.probes[j])))
            # Confirm that three successive deformed states match the reference
            # reversible segment. Identical equilibria on the remaining earlier
            # path are copied from the original solve, explicitly marked by -1
            # in the Newton-iteration column. Never test for force sign alone.
            ok=(D[j]<=14.59 and err<2.e-6 and abs(val[1]-up[j,1])<5.e-6 and abs(val[2]-up[j,2])<1.e-9)
            diag.append([j,a['iter'],a['nodes_loaded'],err,float(ok)])
            if share and len(diag)>=3 and all(row[-1]==1. for row in diag[-3:]):
                for j0 in order[k+1:]:
                    y.append(up[j0]);diag.append([j0,-1,-1,0.,-1.])
                break
            if k%8==0 or k+1==len(order):
                with (build/(stem+'.tmp')).open('wb') as f:
                    np.savez(f,x=x,v=y,diag=diag,elapsed=time.monotonic()-tic+elapsed)
                (build/(stem+'.tmp')).replace(memo)
                print(stem,k,round(D[j],6),'N',round(val[1]*128,4),'sec',round(time.monotonic()-tic+elapsed,2),flush=True)
        y=np.asarray(y);diag=np.asarray(diag)
        assert len(y)==len(order) and np.all(np.diff(y[:,0])<0) and y[:,3].min()>0
        reuse=int(np.sum(diag[:,1]<0))
        if not reuse:assert max(abs(x-z.x).ravel())<1.e-5
        use=(diag[:,1]>=0.)
        n=B['count']
        A=up[np.asarray(order),1]-y[:,1]
        W=-float(trapz(A,y[:,0]))*n
        registered=diag[diag[:,4]==1]
        note0=dict(variant=self.variant,mesh=10,step_stride=step,max_increment_mm=float(max(-np.diff(y[:,0]))),
           **turn, FE_rows_solved=int(sum(use)),lower_equilibrium_rows_reused=reuse,
           last_independent_depth_mm=float(y[use][-1,0]),
           agreement_max_mm=float(max(registered[-3:,3])) if reuse else None,
           cycle_work_same_D_Nmm=W,peak_lip_retention_N=float(n*min(y[:,1])),peak_at_mm=float(y[y[:,1].argmin(),0]),
           net_loading_work_Nmm=float(-n*trapz(up[np.asarray(order),1],y[:,0])),
           end_force_N=float(n*y[-1,1]),max_contact_overstep_um=float(max(y[:,4]))*1000.,
           min_J=float(min(y[:,3])),max_residual_N=float(max(y[:,5])),max_imbalance_N=float(max(y[:,6])),
           elapsed_s=time.monotonic()-tic+elapsed,subdivision_count_this_run=retries)
        tmp=build/(stem+'.tmp')
        with tmp.open('wb')as f:np.savez_compressed(f,fields=fields,v=y,diag=diag)
        tmp.replace(path)
        dump(note,note0)
        memo.unlink(missing_ok=True)
        print(stem,'finished W',round(W,5),'Nmm','min',round(note0['peak_lip_retention_N'],3),'N','s',round(note0['elapsed_s'],2),flush=True)
if __name__=='__main__':
    obj=Cell(sys.argv[1])
    for t in sys.argv[3:]:obj.march(float(t),int(sys.argv[2]),os.getenv('LIP_ALL_STEPS')!='1')
