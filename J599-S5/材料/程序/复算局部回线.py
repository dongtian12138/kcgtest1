"""Restart an equilibrated loaded cell, then remove insertion in small increments.
All poses and reactions at turns are from the same A or B continuation. Forces
are for one lip at G=1 MPa. A zero reaction is never used as a snap criterion.
"""
from 材料参数 import *
import os
if os.environ.get("LIP_REFERENCE")=="1":from 轴对称 import Solid
else:from 轴对称加速 import Fast as Solid
import time,sys
log=result/'局部回线';log.mkdir(exist_ok=True)
def solve(tag,m,targets,step):
    key='L%d_%s'%(m,tag)
    src=root/'输入/局部回线'
    v=np.load(src/(key+'.npz'),allow_pickle=False);up=v['up'];D=up[:,0]
    states=json.loads((src/(key+'.json')).read_text())
    model=Solid('lip',m,kp=12000.,beta=.25,vol_log=True,socket_metal=tag=='socket')
    assert np.allclose([D[0],D[-1]],[model.begin,model.end])
    fields=('D_mm','force_N','energy_Nmm','min_J','max_pen_mm','residual_N','reaction_error_N','inner_radius_mm')
    for target in targets:
        turn=min(states,key=lambda q:abs(q['target_mm']-target))
        assert abs(turn['target_mm']-target)<1.e-6
        s=turn['index'];x=v['x%d'%s]
        stem=key+'_i%03d_k%d'%(s,step)
        file=log/(stem+'.npz')
        if file.exists():continue
        tmp=build/(stem+'_partial.npz')
        flags=log/(stem+'.json')
        tic=time.monotonic();y=[];status=[]
        if tmp.is_file():
            zz=np.load(tmp);y=list(zz['v']);x=zz['x'];status=list(zz['status'])
        print(stem,turn,'resume',len(y),flush=True)
        order=list(range(s,-1,-step))
        if order[-1]!=0:order.append(0)
        for k,j in enumerate(order):
            if k<len(y):continue
            # The first point must already be a true equilibrium for this mesh.
            try:x,a=model.solve(x,D[j],maxiter=180)
            except RuntimeError:
                if not k:raise
                y0=order[k-1]
                for l in range(y0-1,j-1,-1):x,a=model.solve(x,D[l],maxiter=200)
            if not k:
                assert abs(a['force_N']-up[j,1])<1.e-5
                assert abs(a['energy_Nmm']-up[j,2])<1.e-7
            y.append([a[w]for w in fields])
            status.append([j,a['iter'],a['nodes_loaded']])
            if k%8==0 or k==len(order)-1:
                with (build/(stem+'.tmp')).open('wb') as fp:np.savez(fp,x=x,v=y,status=status)
                (build/(stem+'.tmp')).replace(tmp)
                print(stem,k,round(D[j],5),'F128',round(a['force_N']*128,4),'s',round(time.monotonic()-tic,2),flush=True)
        val=np.asarray(y)
        rec=float(abs(x-model.x).max())
        assert rec<1.e-5 and val[:,3].min()>0.
        integ=getattr(np,'trapezoid',None)or np.trapz
        loaded=float(integ(up[:s+1,1],D[:s+1]))
        unloaded=float(integ(val[:,1],val[:,0]))
        out=dict(**turn,mesh=m,variant=tag,stride=step,samples=len(val),recovery_mm=rec,
             min_force_N=float(val[:,1].min()*128),min_at_D_mm=float(val[val[:,1].argmin(),0]),
             cycle_work_Nmm=(loaded+unloaded)*128,max_imbalance_N=float(val[:,6].max()),
             peak_overstep_um=float(val[:,4].max()*1000),min_J=float(val[:,3].min()),solver_s=time.monotonic()-tic)
        np.savez_compressed(file,v=val,status=status)
        dump(flags,out)
        tmp.unlink(missing_ok=True)
        print(out,flush=True)
if __name__=='__main__':solve(sys.argv[1],int(sys.argv[2]),list(map(float,sys.argv[4:])),int(sys.argv[3]))
