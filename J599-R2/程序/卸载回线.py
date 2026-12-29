"""Quasistatic empty-bore and metal-hood validation with load and unload branches."""
from 轴对称 import *
def loop(variant,m,n):
    a=Solid('lip',m,kp=12000.,beta=.25,vol_log=True,socket_metal=(variant=='socket'))
    tag=f"lip_{variant}{m}"
    ident=tag if n==m*80 else tag+'_n'+str(n)
    built=root/'构建/FEM'/ident
    if (built/'curve.json').is_file() and (built/'field.npz').is_file():
        cu=json.loads((built/'curve.json').read_text())
        assert len(cu)==n+1
        x=np.load(built/'field.npz')['coords'][-1]
    else:
        cu,z=a.run(n,save=False)
        x=z[-1]
        built=root/'构建/FEM'/ident;built.mkdir(exist_ok=True)
        (built/'curve.json').write_text(json.dumps(cu,indent=2))
        np.savez_compressed(built/'field.npz',initial=a.x,coords=z,cells=a.q,trace=a.boundary)
        del z
    import hashlib
    sig=hashlib.sha256((built/'curve.json').read_bytes()+a.x.tobytes()+x.tobytes()).hexdigest()
    cache=built/'partial.npz'
    down=[];sample=[]
    if cache.is_file():
        with np.load(cache,allow_pickle=False)as z:
            assert str(z['sig'])==sig
            x=z['last'].copy();down=json.loads(str(z['data']));sample=list(z['history'].copy())
            print('resuming',ident,len(down),flush=True)
    t0=time.time()
    for i,D in enumerate(np.linspace(a.end,a.begin,n+1)):
        if i<len(down):continue
        x,d=a.solve(x,D,maxiter=160)
        down.append(d)
        if (i%max(1,n//80))==0 or i==n:sample.append(x.copy())
        if i%10==0 or i==n:
            tmp=built/'partial.tmp'
            with tmp.open('wb')as stream:
                np.savez(stream,sig=np.array(sig),last=x,data=np.array(json.dumps(down)),history=np.array(sample))
            tmp.replace(cache)
        if i%25==0 or i==n:print('unload',variant,m,i,round(d['force_N'],5),round(d['energy_Nmm'],6),round(time.time()-t0,2),flush=True)
    (built/'unload.json').write_text(json.dumps(down,indent=2))
    np.savez_compressed(built/'return.npz',initial=a.x,coords=np.array(sample),cells=a.q,trace=a.boundary)
    cache.unlink(missing_ok=True)
    def work(c):return np.trapz([d['force_N'] for d in c],[d['D_mm']for d in c])
    print(ident,'work',work(cu),work(down),'end_error_mm',float(np.abs(x-a.x).max()),flush=True)
if __name__=='__main__':loop(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
