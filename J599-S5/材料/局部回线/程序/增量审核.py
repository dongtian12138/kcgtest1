"""Hold sample geometry, nominal turning depth and output convention fixed.
Report force extrema and cycle integrals separately. No fitted correction.
"""
from 生成接触 import *
def overview(v):
    c=np.load(data/'异网格对照.npz')
    sources=[]
    for r in json.loads((data/'异网格对照.json').read_text()):
        if r['variant']==v:sources.append((r,c[r['key']]))
    x=np.load(data/('L10_'+v+'.npz'))
    up=x['up'];down=x['down']
    sources.append((dict(key='L10_full_'+v,variant=v,target_mm=15.0114,mesh=10,stride=1),np.c_[up[:,0],up[:,1],down[:,1],down[:,2]]))
    for f in sorted(samples.glob(v+'_i*.npz')):
        r=json.loads((result/(f.stem+'.json')).read_text())
        a=np.load(f)['v'][::-1]
        sources.append((dict(key=f.stem,variant=v,target_mm=r['target_mm'],mesh=10,stride=r['step_stride']),
                        np.c_[a[:,0],np.interp(a[:,0],up[:,0],up[:,1]),a[:,1],a[:,2]]))
    logs=[]
    for r,a in sources:
        D,L,T,U=a.T
        cfg='A' if v=='empty'else 'B'
        info=dict(variant=cfg,target_mm=r['target_mm'],actual_turn_mm=D[-1],mesh=r['mesh'],grid_stride=r['stride'],
              step_mm=(up[-1,0]-up[0,0])/(40*r['mesh'])*r['stride'],points=len(a),retention_N=n*T.min(),
              extremum_mm=D[T.argmin()]if T.min()<0 else None,loop_work_Nmm=n*trapz(L-T,D),
              max_return_energy_Nmm=max(U)*n,key=r['key'])
        logs.append(info)
    return logs,sources
def independent(v,sources):
    table=out/('local_lip_'+v+'.npz')
    if not table.is_file():return []
    law=Contact.open(table)
    rows=[]
    for r,a in sources:
        if r['mesh']==10 and r['stride']==1:continue
        D,L,T,U=a.T
        y=law.branch(D,D[-1])
        s=law.cycle(D[-1])
        errs=(y-T)*n
        rows.append(dict(variant='A'if v=='empty'else 'B',source=r['key'],target_mm=r['target_mm'],M_mm=D[-1],
                         observed_min_N=n*min(T),m10_predicted_min_N=n*min(y),rms_N=np.sqrt(np.mean(errs**2)),
                         max_abs_N=max(abs(errs)),reference_same_load_Nmm=n*trapz(L-T,D),m10_cycle_Nmm=n*s))
    return rows
if __name__=='__main__':
    full=[];check=[]
    for v in ('empty','socket'):
        r,x=overview(v);full+=r;check+=independent(v,x)
    full.sort(key=lambda x:(x['variant'],x['target_mm'],x['mesh'],x['grid_stride']))
    write(result/'卸载增量与网格.csv',full)
    write(result/'异网格及异增量预测.csv',check)
    print(len(full),'controls',len(check),'evaluations')
