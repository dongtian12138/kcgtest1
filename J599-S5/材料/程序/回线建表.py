"""Leave-out validation of single-return tabulation at local historical depth.
Rates, elapsed time and detent phase never enter this interface.
"""
from 材料参数 import *
from 胶唇记忆 import LipHistory
import csv
log=result/'局部回线'
xi=np.linspace(0.,1.,401)
trapz=getattr(np,'trapezoid',None)or np.trapz
def records(variant,m=8,stride=4):
    src=np.load(root/('输入/局部回线/L%d_%s.npz'%(m,variant)))
    up,down=src['up'],src['down']
    q=[]
    for f in sorted(log.glob('L%d_%s_i*_k%d.json'%(m,variant,stride))):
        row=json.loads(f.read_text())
        v=np.load(f.with_suffix('.npz'))['v'][::-1]
        assert abs(v[-1,0]-row['D_mm'])<1.e-9
        assert np.all(np.diff(v[:,0])>0.)
        q.append((row,v))
    return q,up,down
def deposit(name,p):
    # Both Python and C++ consume the same dense array of doubles.
    target=data/(name+'.npz')
    x={k:p[k]for k in ['peak_mm','xi','deficit_N_MPa','local_cycle_work_Nmm_MPa']}
    tmp=build/(name+'_new.npz')
    np.savez_compressed(tmp,**x)
    tmp.replace(target)
def model(variant,path,up,full,output=False):
    D0=up[0,0];end=up[-1,0]
    M=[D0];H=[np.zeros_like(xi)]
    src=[]
    for r,z in path:
        reversible_check=(r['target_mm']==14.59 and r['tag']=='matched')
        if r['tag']!='learn' and not reversible_check:continue
        m=z[-1,0]
        q=D0+xi*(m-D0)
        # Difference on the SAME points, so a sparsely sampled return does not
        # create spurious tension merely by interpolating a curved load ramp.
        paired=np.interp(z[:,0],up[:,0],up[:,1])-z[:,1]
        delta=np.interp(q,z[:,0],paired)
        # The reversible control covers the low-penetration range. A separate
        # branch is unnecessary there only if the states agree within the FE
        # reaction tolerance. Keep the signed raw difference in the audit.
        raw_max=float(max(abs(paired))*128)
        raw_work=float(trapz(paired,z[:,0])*128)
        if reversible_check:
            assert raw_max<2.e-4,('low-stroke control is hysteretic',raw_max,raw_work)
            delta=np.zeros_like(xi)
        # Both branches meet at the very same accepted loaded solution and
        # the same free state. Report the solver roundoff at those boundaries.
        error=float(max(abs(delta[0]),abs(delta[-1])))
        assert error<1.e-6
        delta[0]=delta[-1]=0.
        M.append(m);H.append(delta)
        src.append(dict(M_mm=m,tag='L8',target_mm=r['target_mm'],endpoint_error_N=128*error,
           FE_work_Nmm=r['cycle_work_Nmm'],same_stations_FE_work_Nmm=raw_work,raw_max_abs_N=raw_max,reversible_control=reversible_check,table_work_Nmm=128*(m-D0)*trapz(delta,xi),
           minimum_deficit_N=128*float(min(delta))))
    assert abs(full[0,0]-D0)<1.e-9 and abs(full[-1,0]-end)<1.e-9
    M.append(end);H.append(np.interp(D0+xi*(end-D0),full[:,0],full[:,1]-full[:,3]))
    law=LipHistory(np.array(M),xi,np.array(H))
    cycle=np.array([law.cycle(x)for x in M])
    if output:
        deposit('local_lip_'+variant,dict(peak_mm=law.peak,xi=xi,deficit_N_MPa=law.delta,local_cycle_work_Nmm_MPa=cycle))
        dump(result/('回线节点_'+variant+'.json'),src)
    return law
def report(variant,stamp=False):
    rec,up,down=records(variant)
    m8full=np.column_stack([up[:,:3],down[:,1:3]])
    full=np.loadtxt(data/('lip_'+variant+'.csv'),delimiter=',',skiprows=1)
    lib=model(variant,rec,up,full,stamp)
    ref=model(variant,rec,up,m8full)
    extra=records(variant,10,5)[0]
    fine=records(variant,8,2)[0]
    rows=[]
    for r,z in rec+extra+fine:
        same=r['mesh']==8 and r['stride']==4
        if same and r['tag']!='holdout':continue
        M=float(z[-1,0]);D=z[:,0]
        L=ref if r['mesh']==8 else lib
        curve=up if r['mesh']==8 else full
        f=np.interp(D,curve[:,0],curve[:,1])
        R=L.branch(D,M,f)
        a=(R-z[:,1])*128
        old=(f-z[:,1])*128
        FL10=np.interp(D,full[:,0],full[:,1])
        deployed=lib.branch(D,M,FL10)
        terr=(deployed-z[:,1])*128
        paired=np.interp(D,curve[:,0],curve[:,1])-z[:,1]
        Wpaired=float(trapz(paired,D)*128)
        rows.append(dict(variant=variant,target_mm=r['target_mm'],turn_D_mm=M,
            evaluation='L8_holdout' if same and r['tag']=='holdout' else ('L10_mesh_transfer'if r['mesh']==10 else 'L8_refine_stride'),
            mesh=r['mesh'],stride=r['stride'],FE_min_N=128*min(z[:,1]),predicted_min_N=128*min(R),
            max_abs_error_N=float(max(abs(a))),rms_N=float(np.sqrt(np.mean(a*a))),
            prior_max_abs_N=float(max(abs(old))),prior_rms_N=float(np.sqrt(np.mean(old*old))),
            actual_work_dense_load_Nmm=r['cycle_work_Nmm'],actual_work_Nmm=Wpaired,predicted_work_Nmm=128*L.cycle(M),
            work_error_Nmm=128*L.cycle(M)-Wpaired,as_used_L10_baseline_rms_N=float(np.sqrt(np.mean(terr*terr))),as_used_L10_min_N=128*min(deployed)))
    return rows
if __name__=='__main__':
    import sys
    out=[]
    for variant in ('empty','socket'):
        out+=report(variant,'--publish' in sys.argv)
    if out:
        with (result/'局部换向留出.csv').open('w')as fp:
            w=csv.DictWriter(fp,fieldnames=list(out[0]),lineterminator='\n');w.writeheader();w.writerows(out)
        print(*out,sep='\n')
