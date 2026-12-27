"""Reapply different mixed loads in CalculiX. Check released Gmsh fields.
Tests only one isolated pin, one leg and one shield tab at a time.
"""
from 柔度 import *
from j599.reduced import cell,shield_one,interp,compliance
def test(part,nonlinear,offgrid=False):
    work=root/'构建/FEM'/(part+'_L4');key=part+('_NL' if nonlinear else '_Cross')
    store=np.load(work/'weights.npz');T=store['tags'];W=store['W']
    z,C,summary=compliance(part)
    assert np.allclose(store['z'],z)
    if offgrid:
        g.clear();g.open(str(work/'gauge.msh'))
        tag,x,_=g.model.mesh.getNodes();xyz=np.zeros((int(tag.max())+1,3));xyz[tag]=x.reshape(-1,3)
        tri=g.model.mesh.getElementsByType(9)[1].reshape(-1,6).astype(int)
        F=tri[:,[[0,3,5],[1,4,3],[2,5,4],[3,4,5]]].reshape(-1,3)
        new_z,load={'pin':([9.754,10.749,11.57,12.474,13.261],[.22,-.08,.076,-.040,.089]),
                 'leaf':([2.033,2.413,3.21],[.17,.054,-.03]),'shield':([8.54,10.118,11.471],[.52,-1.12,-.28])}[part]
        load=np.array(load);new_z=np.array(new_z)
        source=np.array([bandweights(part,xyz[:,2]*rules[part][1],F,k,xyz) for k in new_z])[:,T]
        action=source.T@load
        approx=C@(interp(z,new_z).T@load)
    else:
        if part=='pin':load=interp(z,np.array([9.4615,11.4,12.2])).T@np.array([.6,-.18,.42])
        if part=='leaf':load=cell(12.6,debug=True)['contact_force_per_leaf'][0]
        if part=='shield':
            S=shield_one(14.8,debug=True);load=-S['f'][:len(z)]+S['f'][len(z):]
        action=W.T@load;approx=C@load
    assert abs(np.sum(load)-np.sum(action))<1e-8
    read=T[np.abs(W).sum(axis=0)>1.e-12]
    deck=(work/'unit.inp').read_text()+'*NSET,NSET=READ\n'+''.join(str(e)+'\n' for e in read)
    step='*STEP,NLGEOM,INC=60\n*STATIC\n0.5,1.,1.e-6,0.5\n' if nonlinear else '*STEP\n*STATIC\n'
    deck+=step+'*CLOAD\n'+''.join(f'{tag},1,{v:.14g}\n' for tag,v in zip(T,action) if abs(v)>1.e-14)
    deck+='*NODE PRINT,NSET=READ,FREQUENCY=1000\nU\n*NODE PRINT,NSET=FIXED,TOTALS=ONLY,FREQUENCY=1000\nRF\n*END STEP\n'
    (work/(key+'.inp')).write_text(deck)
    run=sp.run([str(ccx),'-i',key],cwd=work,capture_output=True,text=True)
    (work/(key+'.log')).write_text(run.stdout+run.stderr)
    if run.returncode or 'Job finished' not in run.stdout:raise RuntimeError(run.stdout[-1000:]+run.stderr[-240:])
    raw=(work/(key+'.dat')).read_text().lower()
    vals=np.zeros(int(T.max())+1)
    sub=raw.split('displacements')[-1]
    assert abs(float(sub.splitlines()[0].split()[-1])-1)<1.e-7,sub[:150]
    for line in sub.split('total force')[0].splitlines():
        r=line.split()
        if len(r)==4 and r[0].isdigit():vals[int(r[0])]=float(r[1])
    real=W@vals[T]
    Q=np.array(list(map(float,raw.split('total force')[-1].split()[-3:])))
    Q[0]+=sum(load)
    err=float(np.max(np.abs(real-approx)))
    report=dict(part=part,kind=key,loads_N=load.tolist(),FE_mm=real.tolist(),predicted_mm=approx.tolist(),
                abs_max_um=1000*err,rel_to_peak=err/np.abs(real).max(),reaction_error_N=float(np.linalg.norm(Q)))
    print(key,'max um, relative, reaction',report['abs_max_um'],report['rel_to_peak'],report['reaction_error_N'],flush=True)
    (result/(key+'.json')).write_text(json.dumps(report,indent=2))
    return report
def check(part):
    g.clear();g.open(str(mesh/(part+'_field.msh')))
    view=g.view.getTags()[-1]
    kind,ids,v,t,k=g.view.getModelData(view,0)
    q=np.load(root/'构建/FEM'/(part+'_L4')/'field.npz')
    err=np.max(np.abs(np.asarray(v)[np.argsort(ids)]-q['u'][np.argsort(q['tags'])]))
    assert k==3 and len(ids)==len(q['tags']) and err<1e-8
    v=[json.loads((result/(part+'_L'+str(l)+'.json')).read_text()) for l in range(1,5)]
    s=np.array(v[0]['stations_mm'])
    K=np.array([np.interp(s,a['stations_mm'],a['K_N_per_mm']) for a in v])
    return dict(max_field_error_mm=float(err),read_nodes=len(ids),mesh_stiffness_N_mm=K.tolist(),z_mm=s.tolist(),
            max_L3_L4_relative=float(max(abs(K[2]/K[3]-1))))
if __name__=='__main__':
 g.initialize([],readConfigFiles=False)
 try:
    g.option.setNumber('General.Terminal',0);g.option.setNumber('General.NumThreads',1)
    report={}
    for part in ['pin','leaf','shield']:
        report[part]=check(part)
        if 'fast' not in sys.argv:
            test(part,False,True);test(part,True,False)
    (result/'柔度复核.json').write_text(json.dumps(report,indent=2))
 finally:g.finalize()

