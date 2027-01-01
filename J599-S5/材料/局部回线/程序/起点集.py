"""Copy only registered equilibria from existing R2 m10 source arrays.
The extracted data can be used offline without the original project tree.
"""
import numpy as np,json,sys
from pathlib import Path
here=Path(__file__).resolve().parents[1]
def extract(source):
    out=here/'参考'
    train=[14.59,14.66,14.76,14.80,14.82,14.84,14.86,14.90,14.94,14.98,15.00]
    heldout=[14.72,14.79,14.81,14.83,14.85,14.88,14.92,14.96,14.99]
    for v in ['empty','socket']:
        f=source/'构建/FEM'/('lip_'+v+'10_n400')
        pos=np.load(f/'field.npz',allow_pickle=False)
        x=pos['coords']
        def branch(key):
            return np.array([[r[k]for k in ('D_mm','force_N','energy_Nmm','min_J','max_pen_mm','residual_N','reaction_error_N','inner_radius_mm')]
              for r in json.loads((f/(key+'.json')).read_text())])
        u=branch('curve');r=branch('unload')[::-1]
        D=u[:,0]
        spec={}
        for k,seq in [('training',train),('leave_out',heldout),('whole_cycle',[15.0114])]:
            for target in seq:
                j=int(np.argmin(abs(D-target)))
                assert j not in spec
                spec[j]=dict(index=j,role=k,target_mm=target,turn_D_mm=float(D[j]))
        # Shape fingerprints are solely a check of the recovered low-deformation
        # branch. The constitutive solution is recomputed down to that branch.
        ids=np.unique(pos['trace'])
        R=x[:,ids,0];S=x[:,ids,1]
        depth=D[:,None]-S
        p=np.where(depth>1.37,R-.46355,-1.).max(1)
        probes=np.unique(np.r_[np.arange(0,x.shape[1],31),ids])
        np.savez_compressed(out/('L10_'+v+'.npz'),up=u,down=r,indices=probes,probes=x[:185,probes,:],
                            overhang=p,deepest=depth.max(1),**{'x%d'%j:x[j] for j in spec})
        (out/('L10_'+v+'.json')).write_text(json.dumps(list(spec.values()),indent=2)+'\n')
        print(v,'ready',len(spec))
if __name__=='__main__':extract(Path(sys.argv[1]))
