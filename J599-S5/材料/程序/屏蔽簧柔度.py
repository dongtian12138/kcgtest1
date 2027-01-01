from 二次单元 import *
def matrices(crest,t,level):
    part='shield'
    folder,txt,tags,xyz,W,info=make(part,t,level,crest)
    d=build/'influence'/folder.name
    d.mkdir(exist_ok=True,parents=True)
    folder=d
    s=emi_sections(crest)
    vals=[];react=[];t0=time.time()
    n=len(s)
    picked=tags[W.max(axis=0)>1.e-13]
    jobs=[(i,axis)for axis in (1,3)for i in range(n)]
    for i,axis in jobs:
        w=W[i];F=.1 if part!='shield' else -.1
        use=picked
        name='sample_%02d_%d'%(i,axis)
        st='*NSET,NSET=READ\n'+''.join(str(tag)+'\n' for tag in use)
        st+='*STEP\n*STATIC\n*CLOAD\n'+''.join(f'{int(tag)},{axis},{F*u:.14g}\n' for tag,u in zip(tags,w) if u>0.)
        st+='*NODE PRINT,NSET=READ\nU\n*NODE PRINT,NSET=FIXED,TOTALS=ONLY\nRF\n*END STEP\n'
        (folder/(name+'.inp')).write_text(txt+st);(folder/(name+'.loads')).write_text(st)
        run=sp.run([str(ccx),'-i',name],cwd=folder,capture_output=True,text=True)
        (folder/(name+'.log')).write_text(run.stdout+run.stderr)
        if run.returncode or 'Job finished' not in run.stdout or '*ERROR' in run.stdout:
            raise RuntimeError(run.stdout[-1400:]+run.stderr[-500:])
        raw=(folder/(name+'.dat')).read_text().lower()
        disp=np.zeros_like(xyz);count=0
        for line in raw.split('displacements',1)[1].split('total force')[0].splitlines():
            t=line.split()
            if len(t)==4 and t[0].isdigit():
                disp[int(t[0])]=list(map(float,t[1:4]));count+=1
        assert count==len(use),(count,len(use))
        Q=np.array(list(map(float,raw.split('total force')[-1].split()[-3:])))
        Q[axis-1]+=F;err=float(np.linalg.norm(Q))
        assert err<1.e-6,err
        react.append(err)
        vals.append(np.r_[W@disp[tags,0],W@disp[tags,2]]/F)
        for ext in ['.inp','.frd','.cvg','.sta','.12d']:(folder/(name+ext)).unlink(missing_ok=True)

    C=np.array(vals).T
    rel=float(np.max(abs(C-C.T))/abs(C).max());C=.5*(C+C.T)
    eig=np.linalg.eigvalsh(C)
    info.update(max_reciprocity_relative=rel,lambda_min_mm_N=float(eig[0]),max_force_balance_error_N=max(react),n_cases=len(jobs),
                stations_mm=s.tolist(),K_N_per_mm=(1/C.diagonal()).tolist())
    (folder/'check.json').write_text(json.dumps(info,indent=2))
    assert rel<3.e-6 and eig[0]>0.,info
    dump(result/(info['name']+'_flex.json'),info)
    np.savetxt(result/(info['name']+'_flex.csv'),C,delimiter=',',header=','.join(str(q)+str(k)for k in ('r','z')for q in s),comments='',fmt='%.14g')
    print(info['name'],'reciprocity',rel,'balance',max(react),'s',round(time.time()-t0,2),flush=True)
    return C,info

if __name__=='__main__':
    mesh_start()
    try:
        for arg in sys.argv[1:]:
            c,t,L=map(int,arg.split('_'))
            matrices(c/1000,t/1000,L)
    finally:g.finalize()
