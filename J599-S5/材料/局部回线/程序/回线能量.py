"""Signed local work/energy defects, compared without clipping either sign."""
from 生成接触 import *
def ec(f,u,d):
    dq=.5*(f[1:]+f[:-1])*np.diff(d)
    du=np.diff(u)
    x=(dq-du)*n
    return [float(n*sum(dq)),float(n*sum(du)),float(sum(x)),float(x.min()),float(x.max()),float(sum(x[x<0.])),float(sum(x[x>0.]))]
def allcases():
    vals=[]
    for v in ('empty','socket'):
        loaded,up,tab=rows(v)
        for r in loaded:
            k=r['index']+1;ua=up[:k]
            down=r['return_path'][::-1]
            q=ec(ua[:,1],ua[:,2],ua[:,0]);p=ec(down[:,1],down[:,2],down[:,0])
            assert abs(q[1]+p[1])<1.e-5
            record=dict(variant=v,target_mm=r['target_mm'],M_mm=r['turn_D_mm'],role=r['role'],source=r['source'],
                        minimum_return_N=float(min(down[:,1]))*n,net_cycle_Nmm=q[0]+p[0])
            for key,group in [('up',q),('down',p)]:
                for name,val in zip(('work','energy_change','work_minus_energy','most_negative_increment',
                                      'largest_increment','negative_increments_sum','positive_increments_sum'),group):
                    record[key+'_'+name+'_Nmm']=val
            vals.append(record)
    write(result/'单元外功与势能.csv',vals)
if __name__=='__main__':allcases()
