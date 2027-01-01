"""Same empty contact cell, rear ledge and edge restraint changed separately."""
from 轴对称 import Solid
from 材料参数 import *
import sys,time
def case(name,m,n):
    kw=dict(kp=12000.,beta=.25,vol_log=True)
    if name=='free':kw['edge']='free'
    if name=='straight':kw['straight']=True
    if name=='wire':kw['socket_metal']=True
    if name=='penalty':kw['kp']=24000.
    z=Solid('lip',m,**kw)
    key='环口_%s_L%d_n%d'%(name,m,n)
    x=z.x.copy()
    j=0;values=[];t0=time.time();d=np.linspace(z.begin,z.end,n+1)
    for D in np.r_[d,d[::-1]]:
        x,a=z.solve(x,D,maxiter=200)
        values.append([a[k]for k in ('D_mm','force_N','energy_Nmm','min_J','max_pen_mm','residual_N','reaction_error_N','inner_radius_mm')])
        if j%40==0:print(name,m,n,j,'s',round(time.time()-t0,2),'N',float(a['force_N'])*128,flush=True)
        j+=1
    assert max(abs(x-z.x).ravel())<1.e-5
    np.savetxt(result/(key+'.csv'),np.array(values),header='D_mm,force_N,energy_Nmm,min_J,max_pen_mm,residual_N,reaction_error_N,inner_radius_mm',delimiter=',',comments='',fmt='%.12g')
if __name__=='__main__':
    m,n=map(int,sys.argv[1:3])
    for name in sys.argv[3:]:case(name,m,n)
