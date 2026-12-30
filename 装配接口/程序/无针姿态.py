"""Independent unpopulated insert check on an ordered, decimated trajectory.
Both evaluations follow exactly the same sampled poses. The result tests the
force-table implementation (including unloading) and never edits ground scores.
"""
import argparse,json
from pathlib import Path
from 偏心实程 import poses,compile_query,read,sha,np
from 物理回读 import Model
def verify(asset,trial,out):
    recipe=read(asset/'model_provenance.json')
    model=Model.from_build(recipe)
    assert model.variant in 'AB' and model.npairs==0
    n,ts,get,err=poses(trial,False)
    # Subset defined by time, plus the largest depth and lateral excursion.
    st=read(trial.with_name(trial.name+'-meter')/'summary.json')['stages']['finish']
    assert st['steps']==n
    time_stride=max(1,round(st['Hz']*.02))
    pos=[]
    for j in range(0,n,32768):
        p,_=get(np.arange(j,min(n,j+32768)))
        pos.append(p)
    p=np.vstack(pos)
    idx=np.unique(np.r_[np.arange(0,n,time_stride),len(p)-1,(-p[:,2]).argmax(),np.linalg.norm(p[:,:2],axis=1).argmax()])
    x,q=get(idx);v=q.as_rotvec()
    packet=np.c_[-x[:,2],-v[:,2],v[:,:2],x[:,:2]]
    lib,error,ask=compile_query(asset)
    value=ask(packet)
    zero=float(np.max(abs(value[:,5:15])))
    assert zero==0. and value[:,20:22].max()==0.
    src=model.model/'力学'
    lip=np.loadtxt(src/f'lip_{model.tag}.csv',delimiter=',',skiprows=1)
    annulus=np.loadtxt(src/'seal_ring.csv',delimiter=',',skiprows=1)
    points=np.loadtxt(model.model/'contacts.csv',delimiter=',',skiprows=1,usecols=(3,4))
    radius=.5*(model.S['seal_r_inner']+model.S['Rguide'])
    a=np.pi/24*(np.arange(48)+.5)
    bore=radius*np.c_[np.cos(a),np.sin(a)]
    Z=q.as_matrix()[:,2,:]
    lip_depth=-x[:,2:3]-Z[:,:2]@points.T+(1-Z[:,2:3])*model.B['lip_a']
    ring_depth=-x[:,2:3]-Z[:,:2]@bore.T
    props=recipe['law']['material']
    ring=props['G_ring']*np.interp(ring_depth,*annulus[:,:2].T,left=0.).mean(1)
    state=np.zeros(len(points),bool);flips=0;vals=[]
    for row in lip_depth:
        new=(state|(row>=model.S['shoulder']))&(row>=lip[0,0])
        flips+=int((new!=state).sum());state=new
        vals.append(np.where(state,np.interp(row,lip[:,0],lip[:,3],left=0.),
            np.interp(row,lip[:,0],lip[:,1],left=0.)).sum()*props['G_lip'])
    delta=value[:,17]-np.array(vals)-ring
    report=dict(case=trial.name,model=recipe['version'],status=read(trial/'result.json')['outcome'],frames=n,checked=len(idx),
        stride_steps=time_stride,pose_errors=err,metal_pairs=0,metal_force_bound_N=zero,
        max_seal_error_N=float(np.max(np.abs(delta))),max_ring_N=float(ring.max()),max_lips_N=float(max(vals)),branch_changes=flips,
        deepest_mm=float(-x[:,2].min()),max_tilt_deg=float(np.degrees(np.arccos(Z[:,2].clip(-1.,1.))).max()),
        registration_under_lip_mm=float(np.linalg.norm(x[:,:2],axis=1)[-x[:,2]>lip[0,0]].max(initial=0.)),
        data_sha=sha(trial/'finish/trajectory.csv.poses'))
    print(report,flush=True);out.mkdir(exist_ok=True,parents=True)
    (out/(trial.name+'_无针.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    assert report['max_seal_error_N']<.05
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('build',type=Path);p.add_argument('run',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();verify(a.build.resolve(),a.run.resolve(),a.out.resolve())
