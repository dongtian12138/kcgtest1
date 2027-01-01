"""Compare a true partial reversal with the legacy full-stroke latch.
Short path, same start mesh, same unloaded cell for every maximum D.
"""
from 轴对称 import Solid
from 材料参数 import *
import time
def test(m=3,n=120):
    z=Solid('lip',m,kp=12000.,beta=.25,vol_log=True)
    x=z.x.copy()
    d=np.linspace(z.begin,z.end,n+1)
    starts={int(np.argmin(abs(d-v))):None for v in (14.66,14.80,14.89,14.98,z.end)}
    load=[]
    for j,D in enumerate(d):
        x,a=z.solve(x,D,maxiter=200)
        load.append(a['force_N']*128.)
        if j in starts:starts[j]=x.copy()
    out=[]
    for k,x0 in starts.items():
        vals=[];x=x0
        for i in range(k,-1,-1):
            x,a=z.solve(x,d[i],maxiter=200)
            vals.append((d[i],load[i],128*a['force_N'],128*a['energy_Nmm'],a['min_J']))
        v=np.array(vals)
        np.savetxt(result/('胶唇局部回转_L%d_%d.csv'%(m,k)),v,delimiter=',',comments='',header='D_mm,ascending_N,descending_N,U_return_Nmm,min_J',fmt='%.12g')
        integ=getattr(np,'trapezoid',None) or np.trapz
        loop=float(integ(v[:,2]-v[:,1],v[:,0]))
        q=dict(mesh=m,start_index=k,start_D_mm=float(d[k]),full_shoulder=k==n,
              FE_min_N=float(min(v[:,2])),ascending_min_N=float(min(v[:,1])),cycle_work_Nmm=loop,
              max_difference_from_ascending_N=float(max(abs(v[:,2]-v[:,1]))),
              recovery_mm=float(np.max(abs(x-z.x))))
        print(q,flush=True);out.append(q)
        dump(result/'局部换向检查.json',out)
if __name__=='__main__':test()
