"""Extract pre-declared training and holdout turn states from the same loaded R2 meshes."""
from 材料参数 import *
import sys
learn=[14.66,14.76,14.80,14.82,14.84,14.86,14.90,14.94,14.98,15.00]
test=[14.72,14.79,14.81,14.83,14.85,14.88,14.92,14.96,14.99]
def extract(source,m=8):
    out=root/'输入/局部回线'
    out.mkdir(parents=True,exist_ok=True)
    for v in ('empty','socket'):
        folder=source/'构建/FEM'/('lip_'+v+str(m)+'_n'+str(m*40))
        pos=np.load(folder/'field.npz',allow_pickle=False)
        x=pos['coords'];nz=np.unique(pos['trace'])
        key='L%d_%s'%(m,v)
        def get(name):
            a=json.loads((folder/(name+'.json')).read_text())
            return np.array([[r[k]for k in ('D_mm','force_N','energy_Nmm','min_J','max_pen_mm','residual_N','reaction_error_N','inner_radius_mm')]for r in a])
        up=get('curve');down=get('unload')[::-1]
        assert np.allclose(up[:,0],down[:,0])
        D=up[:,0];states={}
        for role,turns in [('learn',learn),('holdout',test),('matched',[14.4,14.48,14.54,14.59,14.73,15.0114])]:
            for target in turns:
                j=int(np.argmin(abs(D-target)))
                if j in states:continue
                states[j]=dict(tag=role,index=j,target_mm=target,D_mm=float(D[j]))
        if m==10:states={j:w for j,w in states.items() if w['target_mm'] in [14.80,14.84,14.90,14.94,14.96,14.98,15.00]}
        table=x[:,nz]
        b=D[:,None]-table[:,:,1]-B['cup_entry']
        u=np.max(np.where(b>0.,table[:,:,0]-B['bore_d']*.5,-1.),axis=1)
        np.savez_compressed(out/(key+'.npz'),up=up,down=down,overhang=u,deepest=b.max(1),**{'x%d'%j:x[j]for j in states})
        dump(out/(key+'.json'),list(states.values()))
        print(key,len(states))
if __name__=='__main__':extract(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 8)
